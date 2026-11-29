import argparse
import gc
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import check_manifest_settings, configuration, image_path, load_manifest, new_directory, sha256, write_json
from conditions import wrong_permutation
from dataset import read_split


SCALES = (0.01, 0.1, 1.0, 10.0)


def encoder(settings, shape):
    if sha256(settings['initial_weights']) != settings['initial_sha256']:
        raise ValueError('ConvNeXt-Tiny 权重指纹不一致')
    backbone = tf.keras.applications.ConvNeXtTiny(include_top=False, include_preprocessing=True,
        weights=settings['initial_weights'], input_shape=(*shape, 3), pooling='avg')
    backbone.trainable = False
    return backbone


def extract(backbone, rows, root, modality, shape, batch_size):
    paths = [image_path(root, row[modality]) for row in rows]
    data = tf.data.Dataset.from_tensor_slices(paths)

    def load(path):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        return tf.image.resize(tf.cast(image, tf.float32), shape)

    data = data.map(load, num_parallel_calls=4).batch(batch_size).prefetch(1)
    chunks = [backbone(images, training=False).numpy() for images in data]
    result = np.concatenate(chunks, axis=0)
    if result.shape != (len(rows), 768) or not np.isfinite(result).all():
        raise ValueError('图像特征尺寸或数值无效')
    return result


def fit_predict(train, validation, train_labels, validation_labels, groups, replaced_validation=None):
    folds = list(GroupKFold(n_splits=5).split(train, train_labels, groups))
    scores = []
    for scale in SCALES:
        predictions = np.empty(len(train_labels), dtype=np.int64)
        for fit_indices, held_indices in folds:
            scaler = StandardScaler().fit(train[fit_indices])
            model = LogisticRegression(C=scale, max_iter=1000)
            model.fit(scaler.transform(train[fit_indices]), train_labels[fit_indices])
            predictions[held_indices] = model.predict(scaler.transform(train[held_indices]))
        scores.append(float(accuracy_score(train_labels, predictions)))
    selected = SCALES[int(np.argmax(scores))]
    scaler = StandardScaler().fit(train)
    model = LogisticRegression(C=selected, max_iter=1000)
    model.fit(scaler.transform(train), train_labels)
    predicted = model.predict(scaler.transform(validation))
    result = {'selected_c': selected, 'train_group_cv_accuracy': max(scores),
            'validation_accuracy': float(accuracy_score(validation_labels, predicted)),
            'validation_macro_f1': float(f1_score(validation_labels, predicted, average='macro')),
            'validation_predictions': predicted.tolist()}
    if replaced_validation is not None:
        replaced = model.predict(scaler.transform(replaced_validation))
        result['wrong_satellite_accuracy'] = float(accuracy_score(validation_labels, replaced))
        result['wrong_satellite_changed'] = int(np.sum(predicted != replaced))
    return result


def main():
    parser = argparse.ArgumentParser(description='固定 ImageNet 特征的 EST 模态信息检查')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError('batch size 必须为正数')
    settings = configuration()
    check_manifest_settings(settings, load_manifest(args.manifest))
    train = read_split(args.manifest, 'train')
    validation = read_split(args.manifest, 'validation')
    if set(row['sequence'] for row in train) & set(row['sequence'] for row in validation):
        raise ValueError('训练与验证的 Sequence 存在交集')
    output = new_directory(args.output)
    result = {'manifest_sha256': sha256(args.manifest / 'manifest.json'),
              'weights_sha256': settings['initial_sha256'], 'seed': settings['seed'],
              'resolution': {'ground': [224, 448], 'satellite': [224, 224]},
              'counts': {'train': len(train), 'validation': len(validation)}}
    features = {}
    for modality in ('ground', 'satellite'):
        shape = tuple(result['resolution'][modality])
        backbone = encoder(settings, shape)
        for split, rows in (('train', train), ('validation', validation)):
            values = extract(backbone, rows, settings['data_root'], modality, shape, args.batch_size)
            features[(split, modality)] = values
            np.save(output / f'{split}_{modality}.npy', values)
        tf.keras.backend.clear_session()
        del backbone
        gc.collect()
    train_labels = np.array([int(row['label']) for row in train])
    validation_labels = np.array([int(row['label']) for row in validation])
    groups = np.array([row['sequence'] for row in train])
    result['majority_validation_accuracy'] = float(np.mean(validation_labels ==
        np.bincount(train_labels, minlength=3).argmax()))
    result['models'] = {}
    for name, modalities in (('ground', ('ground',)), ('satellite', ('satellite',)),
                             ('joint', ('ground', 'satellite'))):
        train_features = np.concatenate([features[('train', item)] for item in modalities], axis=1)
        validation_features = np.concatenate([features[('validation', item)] for item in modalities], axis=1)
        replaced = None
        if name == 'joint':
            replaced = np.concatenate([features[('validation', 'ground')],
                features[('validation', 'satellite')][wrong_permutation(len(validation), settings['seed'])]], axis=1)
        result['models'][name] = fit_predict(train_features, validation_features, train_labels,
                                             validation_labels, groups, replaced)
    ground = np.array(result['models']['ground']['validation_predictions'])
    joint = np.array(result['models']['joint']['validation_predictions'])
    result['joint_vs_ground'] = {
        'corrected': int(np.sum((ground != validation_labels) & (joint == validation_labels))),
        'corrupted': int(np.sum((ground == validation_labels) & (joint != validation_labels)))}
    validation_groups = np.array([row['sequence'] for row in validation])
    group_names = np.unique(validation_groups)
    differences = (joint == validation_labels).astype(np.float64) - (ground == validation_labels)
    random = np.random.default_rng(settings['seed'])
    samples = np.empty(settings['bootstrap_repetitions'])
    indices = [np.flatnonzero(validation_groups == name) for name in group_names]
    for index in range(len(samples)):
        selected = random.integers(len(group_names), size=len(group_names))
        chosen = np.concatenate([indices[item] for item in selected])
        samples[index] = differences[chosen].mean()
    result['joint_vs_ground']['accuracy_difference'] = float(differences.mean())
    result['joint_vs_ground']['sequence_bootstrap_95'] = np.quantile(samples, [.025, .975]).tolist()
    write_json(output / 'result.json', result)
    print({name: {key: value for key, value in model.items() if key != 'validation_predictions'}
           for name, model in result['models'].items()}, flush=True)


if __name__ == '__main__':
    main()
