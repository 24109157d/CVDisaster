import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit

from common import new_directory, read_csv, require_compute_node, sha256, write_json
from conditions import wrong_permutation
from evaluate import metrics
from probe import difference, fit
from restored import Position, SatelliteModulation, classifier, BaseLoss


CASES = ('joint', 'global_read', 'balanced_read', 'weak_modulation')


def build(shapes, case, seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    inputs = {name: tf.keras.Input(shape, name=name) for name, shape in shapes.items()}
    ground = Position(name='ground_position')(tf.keras.layers.Dense(256, name='ground_projection')(inputs['ground']))
    ground = tf.keras.layers.Reshape((-1, 256))(ground)
    projection = tf.keras.layers.Dense(256, name='satellite_projection')
    parts = []
    for index, name in enumerate(('satellite', 'local')):
        value = tf.keras.layers.AveragePooling2D(2)(projection(inputs[name]))
        value = Position(name=f'satellite_position_{index}')(value)
        parts.append(tf.keras.layers.Reshape((-1, 256))(value))
    satellite = tf.keras.layers.Concatenate(axis=1)(parts)
    modulation = SatelliteModulation(strength=.03 if case == 'weak_modulation' else .1,
                                     name='satellite_modulation')
    if case == 'global_read':
        target = modulation([ground, parts[0]])
    elif case == 'balanced_read':
        target = .8 * modulation([ground, parts[0]]) + .2 * modulation([ground, parts[1]])
    else:
        target = modulation([ground, satellite])
    g = tf.keras.layers.LayerNormalization(epsilon=1e-5, name='ground_context_norm')(
        tf.keras.layers.GlobalAveragePooling1D()(target))
    s = tf.keras.layers.LayerNormalization(epsilon=1e-5, name='satellite_context_norm')(
        tf.keras.layers.GlobalAveragePooling1D()(satellite))
    joint = tf.keras.layers.Concatenate()([g, s, g * s])
    hidden = tf.keras.layers.Dense(256, activation='gelu', name='joint_projection')(joint)
    outputs = {'final': tf.keras.layers.Activation('linear', name='final')(classifier('shared_classifier')(hidden)),
        'satellite_aux': tf.keras.layers.Activation('linear', name='satellite_aux')(
            classifier('satellite_classifier')(tf.keras.layers.GlobalAveragePooling1D()(satellite)))}
    model = tf.keras.Model(inputs, outputs)
    diagnostic = tf.keras.Model(inputs, [ground, target, satellite])
    return model, diagnostic


def diagnostics(model, diagnostic, held, case):
    ground, target, satellite = diagnostic(held, training=False)
    layer = model.get_layer('satellite_modulation')
    _, attention = layer.reader(layer.norm(ground), layer.satellite_norm(satellite),
                                return_attention_scores=True, training=False)
    count = int(satellite.shape[1]) // 2
    ratio = tf.norm(target - ground, axis=-1) / tf.maximum(tf.norm(ground, axis=-1), 1e-8)
    mass = float(tf.reduce_mean(tf.reduce_sum(attention[..., :count], axis=-1)))
    return {'relative_modulation_mean': float(tf.reduce_mean(ratio)),
            'relative_modulation_max': float(tf.reduce_max(ratio)),
            'joint_reader_probe_global_mass': mass,
            'effective_global_mass': 1. if case == 'global_read' else .8 if case == 'balanced_read' else mass}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require_compute_node()
    if tf.config.list_physical_devices('GPU'):
        raise RuntimeError('配合检查仅使用CPU')
    rows = {name: read_csv(args.cache / f'{name}.csv') for name in ('train', 'held')}
    features = {split: {name: np.load(args.cache / f'{split}_{name}.npy', allow_pickle=False)
                for name in ('ground', 'satellite', 'local')} for split in rows}
    for split in rows:
        for values in features[split].values():
            if len(values) != len(rows[split]) or not np.isfinite(values).all():
                raise ValueError('真实缓存特征无效')
    labels = {split: np.array([int(row['label']) for row in rows[split]]) for split in rows}
    groups = {split: np.array([row['sequence'] for row in rows[split]]) for split in rows}
    output = new_directory(args.output)
    result = {'protocol': 'author_holdout', 'source_sha256': sha256(Path(__file__)),
        'cache_sha256': {path.name: sha256(path) for path in args.cache.glob('*.npy')},
        'manifest_sha256': {split: sha256(args.cache / f'{split}.csv') for split in rows}, 'runs': {}, 'probability': {}}
    shapes = {name: values.shape[1:] for name, values in features['train'].items()}
    for seed in (626, 627, 628):
        reference, _ = build(shapes, 'joint', seed)
        initial = {layer.name: layer.get_weights() for layer in reference.layers if layer.weights}
        prediction = {}
        for case in CASES:
            model, diagnostic = build(shapes, case, seed)
            for layer in model.layers:
                if layer.weights:
                    layer.set_weights(initial[layer.name])
            model.compile(tf.keras.optimizers.Adam(.001),
                loss={'final': BaseLoss(), 'satellite_aux': tf.keras.losses.SparseCategoricalCrossentropy()},
                loss_weights={'final': 1., 'satellite_aux': .1})
            best, best_epoch = -1., 0
            history = []
            rng = np.random.default_rng(seed)
            for epoch in range(1, 31):
                order = rng.permutation(len(labels['train']))
                for start in range(0, len(order), 12):
                    indices = order[start:start + 12]
                    loss = model.train_on_batch({name: x[indices] for name, x in features['train'].items()},
                        {name: labels['train'][indices] for name in ('final', 'satellite_aux')})
                    if not np.isfinite(loss).all():
                        raise ValueError('训练loss无效')
                probability = model(features['held'], training=False)['final'].numpy()
                score = metrics(labels['held'], probability)
                history.append({'epoch': epoch, 'accuracy': score['accuracy'], 'nll': score['nll']})
                if score['accuracy'] > best:
                    best, best_epoch = score['accuracy'], epoch
                    best_probability = probability
                    model.save_weights(str(output / f'{seed}_{case}.h5'))
            model.load_weights(str(output / f'{seed}_{case}.h5'))
            prediction[case] = best_probability.argmax(axis=1)
            train_probability = model(features['train'], training=False)['final'].numpy()
            record = {**metrics(labels['held'], best_probability), 'epoch': best_epoch,
                'predictions': prediction[case].tolist(), 'history': history,
                'train': metrics(labels['train'], train_probability),
                'diagnostics': diagnostics(model, diagnostic, features['held'], case)}
            if case != 'joint':
                record['vs_joint'] = difference(prediction[case], prediction['joint'], labels['held'], groups['held'], seed)
            # 相同权重下打乱两个卫星尺度，测量预测对配对关系的响应。
            order = wrong_permutation(len(labels['held']), seed + 42)
            wrong = {name: value if name == 'ground' else value[order] for name, value in features['held'].items()}
            record['wrong_satellite'] = metrics(labels['held'], model(wrong, training=False)['final'].numpy())
            result['runs'][f'{seed}_{case}'] = record
            write_json(output / 'result.json', result, replace=True)
            print('CASE', seed, case, best, best_epoch, flush=True)
    # 相同留出目标上改变训练子集，检查小权重收益是否依赖一次训练样本选择。
    for seed in (626, 627, 628):
        chosen, _ = next(GroupShuffleSplit(1, train_size=.8, random_state=seed).split(
            labels['train'], groups=groups['train']))
        probabilities = {}
        for name in ('ground', 'satellite'):
            train = features['train'][name].mean(axis=(1, 2))
            held = features['held'][name].mean(axis=(1, 2))
            scaler, classifier_model, _ = fit(train[chosen], labels['train'][chosen], groups['train'][chosen])
            probabilities[name] = classifier_model.predict_proba(scaler.transform(held))
        for weight in (0., .05, .1, .2):
            probability = (1 - weight) * probabilities['ground'] + weight * probabilities['satellite']
            result['probability'][f'{seed}_{weight}'] = {**metrics(labels['held'], probability),
                'training_count': len(chosen), 'vs_ground': difference(probability.argmax(axis=1),
                    probabilities['ground'].argmax(axis=1), labels['held'], groups['held'], seed)}
        write_json(output / 'result.json', result, replace=True)
    print('COMPLETED', flush=True)


if __name__ == '__main__':
    main()
