import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from common import configuration, image_path, new_directory, require_compute_node, write_json, write_csv
from dataset import read_split
from evaluate import metrics
from probe import subset, difference, fit
from restored import spatial_encoder, token_head, BaseLoss


def extract(model, rows, settings, modality, crop=False):
    paths = [image_path(settings['data_root'], row[modality]) for row in rows]
    shape = settings[f'{modality}_shape'][:2]
    def decode(path):
        image = tf.image.resize(tf.io.decode_png(tf.io.read_file(path), channels=3), shape)
        if crop:
            image = tf.image.central_crop(image, .5)
            image = tf.image.resize(image, shape)
        return image
    data = tf.data.Dataset.from_tensor_slices(paths).map(decode, num_parallel_calls=2).batch(4)
    return np.concatenate([model(x, training=False).numpy() for x in data])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require_compute_node()
    if tf.config.list_physical_devices('GPU'):
        raise RuntimeError('本检查只使用 CPU')
    settings = configuration()
    settings['ground_shape'], settings['satellite_shape'] = [224, 448, 3], [224, 224, 3]
    rows = {name: subset(read_split(args.manifest, source), count, 626)
            for name, source, count in [('train', 'refit', 180), ('held', 'test', 120)]}
    output = new_directory(args.output)
    features = {}
    for modality in ('ground', 'satellite'):
        encoder = spatial_encoder(settings, modality)
        for split in rows:
            features[split, modality] = extract(encoder, rows[split], settings, modality)
            if modality == 'satellite':
                features[split, 'local'] = extract(encoder, rows[split], settings, modality, True)
        del encoder
        tf.keras.backend.clear_session()
    for split in rows:
        write_csv(output / f'{split}.csv', rows[split])
        for name in ('ground', 'satellite', 'local'):
            np.save(output / f'{split}_{name}.npy', features[split, name])
    labels = {name: np.array([int(row['label']) for row in values]) for name, values in rows.items()}
    groups = np.array([row['sequence'] for row in rows['held']])
    result = {'protocol': 'author_holdout', 'scope': '冻结真实空间特征，训练投影、注意力、调制和分类层；留出集选择权重并报告成绩', 'runs': {}}
    single = {}
    train_groups = np.array([row['sequence'] for row in rows['train']])
    for modality in ('ground', 'satellite'):
        pooled = {split: features[split, modality].mean(axis=(1, 2)) for split in rows}
        scaler, classifier, selection = fit(pooled['train'], labels['train'], train_groups)
        single[modality] = classifier.predict_proba(scaler.transform(pooled['held']))
    result['probability_fusion'] = {}
    for weight in (0., .05, .1, .2):
        probability = (1 - weight) * single['ground'] + weight * single['satellite']
        result['probability_fusion'][str(weight)] = {**metrics(labels['held'], probability),
            'vs_ground': difference(probability.argmax(axis=1), single['ground'].argmax(axis=1),
                                    labels['held'], groups, 626)}
    write_json(output / 'result.json', result)
    for seed in (626, 627, 628):
        predictions = {}
        for dual, modulation in ((False, False), (True, False), (False, True), (True, True)):
            name = f'dual{int(dual)}_modulation{int(modulation)}'
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            names = ['ground', 'satellite'] + (['local'] if dual else [])
            inputs = {key: tf.keras.Input(features['train', key].shape[1:], name=key) for key in names}
            outputs = token_head(inputs['ground'], [inputs[key] for key in names[1:]], dual, modulation)
            model = tf.keras.Model(inputs, outputs)
            model.compile(tf.keras.optimizers.Adam(.001),
                loss={'final': BaseLoss(), 'satellite_aux': tf.keras.losses.SparseCategoricalCrossentropy()},
                loss_weights={'final': 1., 'satellite_aux': .1})
            x = {key: features['train', key] for key in names}
            held = {key: features['held', key] for key in names}
            best, best_epoch, best_probability = -1., 0, None
            rng = np.random.default_rng(seed)
            for epoch in range(1, 31):
                order = rng.permutation(len(labels['train']))
                for start in range(0, len(order), 12):
                    indices = order[start:start + 12]
                    loss = model.train_on_batch({key: value[indices] for key, value in x.items()},
                        {key: labels['train'][indices] for key in ('final', 'satellite_aux')})
                    if not np.isfinite(loss).all():
                        raise ValueError('训练 loss 无效')
                probability = model(held, training=False)['final'].numpy()
                accuracy = np.mean(probability.argmax(axis=1) == labels['held'])
                if accuracy > best:
                    best, best_epoch, best_probability = float(accuracy), epoch, probability
                    model.save_weights(str(output / f'{seed}_{name}.h5'))
            predictions[name] = best_probability.argmax(axis=1)
            result['runs'][f'{seed}_{name}'] = {**metrics(labels['held'], best_probability),
                'epoch': best_epoch, 'predictions': predictions[name].tolist()}
            print(seed, name, best, best_epoch, flush=True)
            write_json(output / 'result.json', result, replace=True)
        for left, right in [('dual1_modulation0', 'dual0_modulation0'),
                            ('dual0_modulation1', 'dual0_modulation0'),
                            ('dual1_modulation1', 'dual1_modulation0')]:
            result['runs'][f'{seed}_{left}_vs_{right}'] = difference(
                predictions[left], predictions[right], labels['held'], groups, seed)
    write_json(output / 'result.json', result, replace=True)


if __name__ == '__main__':
    main()
