import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from common import configuration, new_directory, require_compute_node, write_json
from dataset import make_dataset, read_split
from models import build_model, compile_model
from training import Checkpoints


def main():
    parser = argparse.ArgumentParser(description='真实图片及官方权重的 EST 运行检查')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require_compute_node()
    settings = configuration()
    settings.update(ground_shape=[224, 448, 3], satellite_shape=[224, 224, 3], batch_size=3)
    output = new_directory(args.output)
    rows = read_split(args.manifest, 'train')
    rows = [next(row for row in rows if int(row['label']) == label) for label in range(3)]
    inputs, labels = next(iter(make_dataset(rows, settings, 'full')))
    for modality in ('ground', 'satellite'):
        expected = tf.image.resize(tf.io.decode_png(tf.io.read_file(
            str(Path(settings['data_root']) / rows[0][modality])), channels=3), settings[f'{modality}_shape'][:2])
        np.testing.assert_array_equal(inputs[modality][0], expected)
    tf.keras.utils.set_random_seed(settings['seed'])
    model = build_model(settings)
    compile_model(model, settings, steps=1)
    assert model.get_layer('classifier').units == 64
    assert isinstance(model.get_layer('classifier').activation, tf.keras.layers.LeakyReLU)
    assert model.get_layer('dropout').rate == .2
    assert model.get_layer('probabilities').units == 3
    assert isinstance(model.optimizer, tf.keras.optimizers.SGD)
    svi, sat = model.get_layer('svi'), model.get_layer('sat')
    assert not {id(v) for v in svi.weights} & {id(v) for v in sat.weights}
    assert all(layer.trainable for layer in model.layers)
    initial = [branch.trainable_variables[0].numpy().copy() for branch in (svi, sat)]
    before = model(inputs, training=False).numpy()
    np.testing.assert_allclose(before.sum(axis=1), 1., atol=1e-6)
    directory = new_directory(output / 'training')
    config = {'steps': 1, 'stop_epoch': 1, 'settings': settings}
    checkpoint = Checkpoints(model, directory, config, True)
    checkpoint.on_epoch_begin(0)
    result = model.train_on_batch(inputs, labels, return_dict=True)
    assert np.isfinite(list(result.values())).all()
    assert int(model.optimizer.iterations.numpy()) == 1
    for previous, branch in zip(initial, (svi, sat)):
        assert np.any(previous != branch.trainable_variables[0].numpy())
    after = model(inputs, training=False).numpy()
    assert np.any(before != after)
    logs = {**result, 'val_accuracy': float(np.mean(after.argmax(axis=1) == labels.numpy()))}
    checkpoint.on_epoch_end(0, logs)
    model.load_weights(str(directory / 'selected.h5'))
    np.testing.assert_allclose(model(inputs, training=False), after, rtol=1e-6, atol=1e-7)
    model.train_on_batch(inputs, labels)
    restored = Checkpoints(model, new_directory(output / 'restored'), config, True, directory)
    assert restored.completed == restored.best_epoch == 1
    assert int(model.optimizer.iterations.numpy()) == 1
    np.testing.assert_allclose(model(inputs, training=False), after, rtol=1e-6, atol=1e-7)
    write_json(output / 'verification.json', {'checks': ['raw_decode_resize', 'original_classifier',
        'independent_encoders', 'both_encoders_updated', 'weight_roundtrip', 'optimizer_checkpoint_restore'],
        'sample_ids': [row['sample_id'] for row in rows], 'resolution': [settings['ground_shape'], settings['satellite_shape']],
        'training_loss': float(result['loss']), 'tensorflow': tf.__version__,
        'scope': '真实数据的缩小分辨率运行检查；不作为 accuracy 实验'})
    print('MODEL_VERIFIED', flush=True)


if __name__ == '__main__':
    main()
