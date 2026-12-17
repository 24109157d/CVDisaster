import argparse
from pathlib import Path
import warnings

import numpy as np
import tensorflow as tf
from scipy.spatial import cKDTree
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from pyproj import Transformer

from common import (configuration, image_path, load_manifest, new_directory,
                    read_json, require_compute_node, sha256, write_csv, write_json)
from conditions import wrong_permutation
from dataset import read_split
from models import encoder
from probe import difference, fit, subset


SEEDS = (626, 627, 628)
CONDITIONS = ('paired', 'center', 'surroundings', 'grayscale', 'low_resolution')


def report(labels, probability):
    prediction = probability.argmax(axis=1)
    return {'accuracy': float(accuracy_score(labels, prediction)),
            'macro_f1': float(f1_score(labels, prediction, average='macro')),
            'predictions': prediction.tolist()}


def transform_satellite(image, condition):
    image = tf.image.resize(image, (224, 224))
    if condition == 'paired':
        return image
    if condition == 'grayscale':
        return tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(image))
    if condition == 'low_resolution':
        return tf.image.resize(tf.image.resize(image, (16, 16), method='area'), (224, 224))
    if condition not in ('center', 'surroundings'):
        raise ValueError('未知卫星变换')
    mask = tf.pad(tf.ones((112, 112, 1)), ((56, 56), (56, 56), (0, 0)))
    if condition == 'surroundings':
        mask = 1.0 - mask
    # 被遮挡区域使用保留区域的均值，不读取被遮挡像素。
    mean = tf.reduce_sum(image * mask, axis=(0, 1), keepdims=True) / tf.reduce_sum(mask)
    return image * mask + mean * (1.0 - mask)


def satellite_features(model, rows, settings, condition):
    paths = [image_path(settings['data_root'], row['satellite']) for row in rows]

    def decode(path):
        image = tf.cast(tf.io.decode_png(tf.io.read_file(path), channels=3), tf.float32)
        return transform_satellite(image, condition)

    data = tf.data.Dataset.from_tensor_slices(paths).map(decode, num_parallel_calls=2).batch(8).prefetch(1)
    values = np.concatenate([model(images, training=False).numpy() for images in data])
    if values.shape != (len(rows), 768) or not np.isfinite(values).all():
        raise ValueError('卫星特征尺寸或数值无效')
    return values


def coordinates(rows):
    transformer = Transformer.from_crs(4326, 32617, always_xy=True)
    return np.column_stack(transformer.transform(
        [float(row['longitude']) for row in rows], [float(row['latitude']) for row in rows]))


def geographic_probe(train, validation, y, target, groups):
    x, held = coordinates(train), coordinates(validation)
    scores = []
    choices = (3, 9, 21, 51)
    for count in choices:
        predictions = np.empty(len(y), dtype=int)
        for fitting, testing in GroupKFold(3).split(x, y, groups):
            model = KNeighborsClassifier(n_neighbors=count, weights='distance').fit(x[fitting], y[fitting])
            predictions[testing] = model.predict(x[testing])
        scores.append(float(np.mean(predictions == y)))
    count = choices[int(np.argmax(scores))]
    model = KNeighborsClassifier(n_neighbors=count, weights='distance').fit(x, y)
    distance = cKDTree(x).query(held)[0]
    return {**report(target, model.predict_proba(held)), 'selected_neighbors': count,
            'training_group_cv': scores, 'nearest_training_distance_m': distance.tolist()}


def head(kind, seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    regularizer = tf.keras.regularizers.L2(.001)
    ground = tf.keras.Input((768,), name='ground')
    satellite = tf.keras.Input((768,), name='satellite')
    g = tf.keras.layers.Dense(32, activation='tanh', kernel_regularizer=regularizer)(ground)
    s = tf.keras.layers.Dense(32, activation='tanh', kernel_regularizer=regularizer)(satellite)
    if kind == 'product':
        joint = tf.keras.layers.Concatenate()([g, s, g * s])
    elif kind == 'additive_control':
        joint = tf.keras.layers.Concatenate()([g, s, g + s])
    elif kind == 'concat':
        joint = tf.keras.layers.Concatenate()([g, s])
    else:
        raise ValueError('未知融合方式')
    hidden = tf.keras.layers.Dense(64, activation='gelu', kernel_regularizer=regularizer)(joint)
    output = tf.keras.layers.Dense(3, activation='softmax', kernel_regularizer=regularizer)(hidden)
    model = tf.keras.Model([ground, satellite], output)
    model.compile(tf.keras.optimizers.Adam(.001), loss='sparse_categorical_crossentropy')
    return model


def train_head(kind, seed, fitting, y, testing, target, epochs, select):
    model = head(kind, seed)
    rng = np.random.default_rng(seed)
    best, selected = -1., epochs
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        for start in range(0, len(y), 64):
            indices = order[start:start + 64]
            loss = model.train_on_batch([item[indices] for item in fitting], y[indices])
            if not np.isfinite(loss):
                raise ValueError('融合分类器 loss 无效')
        if select:
            probability = model(testing, training=False).numpy()
            score = np.mean(probability.argmax(axis=1) == target)
            if score > best:
                best, selected = score, epoch
    return model, selected


def fusion_probe(features, y, target, groups, validation_groups, validation_rows, output):
    fitting, held = next(GroupShuffleSplit(1, test_size=.2, random_state=626).split(y, y, groups))
    scalers = [StandardScaler().fit(features[('train', item)][fitting]) for item in ('ground', 'satellite')]
    inner = [scaler.transform(features[('train', item)]).astype('float32')
             for item, scaler in zip(('ground', 'satellite'), scalers)]
    scalers = [StandardScaler().fit(features[('train', item)]) for item in ('ground', 'satellite')]
    train = [scaler.transform(features[('train', item)]).astype('float32')
             for item, scaler in zip(('ground', 'satellite'), scalers)]
    validation = [scaler.transform(features[('validation', item)]).astype('float32')
                  for item, scaler in zip(('ground', 'satellite'), scalers)]
    result = {}
    distance, nearest = cKDTree(coordinates(validation_rows)).query(coordinates(validation_rows), k=2)
    column = (nearest[:, 0] == np.arange(len(target))).astype(int)
    nearest = nearest[np.arange(len(target)), column]
    distance = distance[np.arange(len(target)), column]
    if np.any(nearest == np.arange(len(target))):
        raise ValueError('最近卫星替换包含自身')
    for seed in SEEDS:
        current = {}
        for kind in ('concat', 'additive_control', 'product'):
            _, epochs = train_head(kind, seed, [item[fitting] for item in inner], y[fitting],
                                   [item[held] for item in inner], y[held], 40, True)
            model, _ = train_head(kind, seed, train, y, validation, target, epochs, False)
            probability = model(validation, training=False).numpy()
            wrong = []
            for shuffle_seed in range(42, 47):
                replaced = [validation[0], validation[1][wrong_permutation(len(target), shuffle_seed)]]
                wrong.append(report(target, model(replaced, training=False).numpy())['accuracy'])
            current[kind] = {**report(target, probability), 'selected_epoch': epochs,
                             'parameters': model.count_params(), 'wrong_satellite_accuracy': wrong}
            current[kind]['nearest_other_satellite'] = {
                **report(target, model([validation[0], validation[1][nearest]], training=False).numpy()),
                'distance_m': distance.tolist()}
            print('FUSION', seed, kind, current[kind]['accuracy'], 'epoch', epochs, flush=True)
        for control in ('concat', 'additive_control'):
            current[f'product_vs_{control}'] = difference(np.array(current['product']['predictions']),
                np.array(current[control]['predictions']), target, validation_groups, seed)
        result[str(seed)] = current
        write_json(output / 'fusion.json', result, replace=True)
    return result


def image_probe(features, rows, settings, output):
    selected = {name: subset(values, 180 if name == 'train' else 120, 20261129)
                for name, values in rows.items()}
    indices = {}
    for name, values in rows.items():
        positions = {row['sample_id']: index for index, row in enumerate(values)}
        indices[name] = np.array([positions[row['sample_id']] for row in selected[name]])
        write_csv(output / f'image_{name}.csv', selected[name])
    y = np.array([int(row['label']) for row in selected['train']])
    target = np.array([int(row['label']) for row in selected['validation']])
    groups = np.array([row['sequence'] for row in selected['train']])
    validation_groups = np.array([row['sequence'] for row in selected['validation']])
    ground = {name: features[(name, 'ground')][indices[name]] for name in rows}
    scaler, classifier, selection = fit(ground['train'], y, groups)
    ground_prediction = classifier.predict(scaler.transform(ground['validation']))
    result = {'ground': {**report(target, classifier.predict_proba(scaler.transform(ground['validation']))),
                         **selection}, 'conditions': {}}
    model = encoder(settings, 'convnext_tiny', [224, 224, 3], 'satellite')
    model.trainable = False
    paired_models = {}
    for condition in CONDITIONS:
        satellite = {}
        for name in rows:
            if condition == 'paired':
                satellite[name] = features[(name, 'satellite')][indices[name]]
            else:
                satellite[name] = satellite_features(model, selected[name], settings, condition)
            np.save(output / f'{condition}_{name}.npy', satellite[name])
        current = {}
        for modality in ('satellite', 'joint'):
            fitting = satellite['train'] if modality == 'satellite' else np.concatenate(
                [ground['train'], satellite['train']], axis=1)
            held = satellite['validation'] if modality == 'satellite' else np.concatenate(
                [ground['validation'], satellite['validation']], axis=1)
            scaler, classifier, selection = fit(fitting, y, groups)
            probability = classifier.predict_proba(scaler.transform(held))
            current[modality] = {**report(target, probability), **selection,
                'vs_ground': difference(probability.argmax(axis=1), ground_prediction, target,
                                        validation_groups, 626)}
            if condition == 'paired':
                paired_models[modality] = (scaler, classifier)
            base_scaler, base_classifier = paired_models[modality]
            current[modality]['fixed_paired_classifier'] = report(
                target, base_classifier.predict_proba(base_scaler.transform(held)))
        result['conditions'][condition] = current
        write_json(output / 'images.json', result, replace=True)
        print('IMAGE', condition, {key: value['accuracy'] for key, value in current.items()}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description='卫星信息类型与跨视角交互的 CPU 检查')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require_compute_node()
    warnings.filterwarnings('error', category=ConvergenceWarning)
    if tf.config.list_physical_devices('GPU'):
        raise RuntimeError('信息检查只能使用 CPU')
    load_manifest(args.manifest)
    metadata = read_json(args.features / 'result.json')
    settings = configuration()
    if (metadata['manifest_sha256'] != sha256(args.manifest / 'manifest.json')
            or metadata['weights_sha256'] != settings['convnext_sha256']):
        raise ValueError('缓存特征的数据名单或权重指纹不一致')
    rows = {name: read_split(args.manifest, name) for name in ('train', 'validation')}
    if set(row['sequence'] for row in rows['train']) & set(row['sequence'] for row in rows['validation']):
        raise ValueError('训练和验证 Sequence 重合')
    features = {(name, modality): np.load(args.features / f'{name}_{modality}.npy', allow_pickle=False)
                for name in rows for modality in ('ground', 'satellite')}
    for (name, modality), values in features.items():
        if values.shape != (len(rows[name]), 768) or not np.isfinite(values).all():
            raise ValueError(f'缓存特征无效: {name} {modality}')
    output = new_directory(args.output)
    y, target = [np.array([int(row['label']) for row in rows[name]]) for name in rows]
    groups, validation_groups = [np.array([row['sequence'] for row in rows[name]]) for name in rows]
    result = {'source_sha256': sha256(Path(__file__)), 'manifest_sha256': metadata['manifest_sha256'],
              'counts': {name: len(values) for name, values in rows.items()}, 'seeds': SEEDS,
              'interpretation': '固定 ConvNeXt 特征；中心与周围面积不同；图像变换不能确定损伤语义；验证未用于选择 epoch'}
    result['geography'] = geographic_probe(rows['train'], rows['validation'], y, target, groups)
    write_json(output / 'result.json', result)
    result['fusion'] = fusion_probe(features, y, target, groups, validation_groups, rows['validation'], output)
    write_json(output / 'result.json', result, replace=True)
    result['images'] = image_probe(features, rows, settings, output)
    write_json(output / 'result.json', result, replace=True)
    print('COMPLETED', flush=True)


if __name__ == '__main__':
    main()
