import argparse
import gc
from pathlib import Path
import time
import warnings

import numpy as np
import tensorflow as tf
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import (check_manifest_settings, configuration, image_path, load_manifest,
                    new_directory, require_compute_node, sha256, write_csv, write_json)
from conditions import wrong_permutation
from dataset import read_split
from evaluate import metrics
from models import encoder


CASES = ('gcvit_raw', 'gcvit_imagenet', 'convnext_imagenet')
SCALES = (.01, .1, 1., 10.)


def subset(rows, count, seed):
    if count % 3 or count < 9:
        raise ValueError('子集大小需要为不小于 9 的三的倍数')
    rng = np.random.default_rng(seed)
    chosen = []
    for label in range(3):
        positions = [i for i, row in enumerate(rows) if int(row['label']) == label]
        chosen.extend(rng.choice(positions, count // 3, replace=False).tolist())
    return [rows[i] for i in sorted(chosen)]


def extract(model, rows, settings, modality, shape, preprocessing):
    paths = [image_path(settings['data_root'], row[modality]) for row in rows]

    def decode(path):
        image = tf.image.resize(tf.io.decode_png(tf.io.read_file(path), channels=3), shape)
        if preprocessing == 'gcvit_imagenet':
            image = tf.keras.applications.imagenet_utils.preprocess_input(image, mode='torch')
        return image

    data = tf.data.Dataset.from_tensor_slices(paths).map(decode, num_parallel_calls=2).batch(4).prefetch(1)
    result = np.concatenate([model(batch, training=False).numpy() for batch in data])
    if result.ndim != 2 or len(result) != len(rows) or not np.isfinite(result).all():
        raise ValueError('编码特征无效')
    return result


def fit(train, labels, groups):
    folds = list(GroupKFold(n_splits=3).split(train, labels, groups))
    scores = []
    for scale in SCALES:
        prediction = np.empty(len(labels), dtype=np.int64)
        for fitting, held in folds:
            scaler = StandardScaler().fit(train[fitting])
            model = LogisticRegression(C=scale, max_iter=3000, solver='lbfgs')
            model.fit(scaler.transform(train[fitting]), labels[fitting])
            prediction[held] = model.predict(scaler.transform(train[held]))
        scores.append(float(np.mean(prediction == labels)))
    selected = SCALES[int(np.argmax(scores))]
    scaler = StandardScaler().fit(train)
    model = LogisticRegression(C=selected, max_iter=3000, solver='lbfgs').fit(scaler.transform(train), labels)
    return scaler, model, {'selected_c': selected, 'group_cv_accuracy': scores}


def difference(left, right, labels, groups, seed):
    delta = (left == labels).astype(float) - (right == labels)
    unique = np.unique(groups)
    indices = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(seed)
    values = [delta[np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))])].mean()
              for _ in range(2000)]
    return {'accuracy_difference': float(delta.mean()), 'sequence_ci95': np.quantile(values, [.025, .975]).tolist(),
        'corrected': int(np.sum((left == labels) & (right != labels))),
        'corrupted': int(np.sum((left != labels) & (right == labels)))}


def main():
    parser = argparse.ArgumentParser(description='GCViT 与 ConvNeXt 的小型真实图像 CPU 对照')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-count', type=int, default=90)
    parser.add_argument('--validation-count', type=int, default=60)
    args = parser.parse_args()
    require_compute_node()
    warnings.filterwarnings('error', category=ConvergenceWarning)
    if tf.config.list_physical_devices('GPU'):
        raise RuntimeError('CPU 对照不能使用 GPU')
    settings = configuration()
    check_manifest_settings(settings, load_manifest(args.manifest))
    train = subset(read_split(args.manifest, 'train'), args.train_count, settings['seed'])
    validation = subset(read_split(args.manifest, 'validation'), args.validation_count, settings['seed'] + 1)
    if set(row['sequence'] for row in train) & set(row['sequence'] for row in validation):
        raise ValueError('训练和验证 Sequence 重合')
    output = new_directory(args.output)
    write_csv(output / 'train.csv', train)
    write_csv(output / 'validation.csv', validation)
    y = np.array([int(row['label']) for row in train])
    target = np.array([int(row['label']) for row in validation])
    groups = np.array([row['sequence'] for row in train])
    validation_groups = np.array([row['sequence'] for row in validation])
    result = {'seed': settings['seed'], 'manifest_sha256': sha256(args.manifest / 'manifest.json'),
        'train_count': len(train), 'validation_count': len(validation), 'cases': {},
        'resolution': {'ground': [224, 448], 'satellite': [224, 224]},
        'weights': {key: settings[key] for key in ('gcvit_sha256', 'convnext_sha256')},
        'interpretation': '分层小样本、固定预训练特征和线性分类器；用于筛选，不能代表全量微调的网络排名'}
    for case in CASES:
        started = time.monotonic()
        tf.keras.utils.set_random_seed(settings['seed'])
        features = {}
        for modality in ('ground', 'satellite'):
            shape = result['resolution'][modality]
            model = encoder(settings, 'gcvit_tiny' if case.startswith('gcvit') else 'convnext_tiny',
                            [*shape, 3], modality)
            model.trainable = False
            for split, rows in (('train', train), ('validation', validation)):
                features[(split, modality)] = extract(model, rows, settings, modality, shape, case)
                np.save(output / f'{case}_{split}_{modality}.npy', features[(split, modality)])
                print('FEATURES', case, modality, split, len(rows), flush=True)
            del model
            tf.keras.backend.clear_session()
            gc.collect()
        summary, predictions = {}, {}
        for name, names in (('ground', ('ground',)), ('satellite', ('satellite',)), ('full', ('ground', 'satellite'))):
            fitting = np.concatenate([features[('train', item)] for item in names], axis=1)
            held = np.concatenate([features[('validation', item)] for item in names], axis=1)
            scaler, classifier, selected = fit(fitting, y, groups)
            probability = classifier.predict_proba(scaler.transform(held))
            predictions[name] = probability.argmax(axis=1)
            summary[name] = {**metrics(target, probability), **selected, 'predictions': predictions[name].tolist()}
            if name == 'full':
                wrong = []
                for seed in range(42, 47):
                    replaced = np.concatenate([features[('validation', 'ground')],
                        features[('validation', 'satellite')][wrong_permutation(len(validation), seed)]], axis=1)
                    predicted = classifier.predict(scaler.transform(replaced))
                    wrong.append(float(np.mean(predicted == target)))
                summary[name]['wrong_satellite_accuracies'] = wrong
        result['cases'][case] = {'models': summary, 'seconds': time.monotonic() - started,
            'full_vs_ground': difference(predictions['full'], predictions['ground'], target, validation_groups, settings['seed'])}
        write_json(output / 'result.json', result, replace=True)
        print('CASE_COMPLETED', case, {name: summary[name]['accuracy'] for name in summary}, flush=True)
    result['encoder_comparison'] = {}
    for name in ('ground', 'satellite', 'full'):
        left = np.array(result['cases']['gcvit_imagenet']['models'][name]['predictions'])
        right = np.array(result['cases']['convnext_imagenet']['models'][name]['predictions'])
        result['encoder_comparison'][name] = difference(left, right, target, validation_groups, settings['seed'])
    write_json(output / 'result.json', result, replace=True)


if __name__ == '__main__':
    main()
