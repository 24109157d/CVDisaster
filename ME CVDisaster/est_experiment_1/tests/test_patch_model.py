import numpy as np
import tensorflow as tf

from common import ROOT, configuration, read_json
from dataset import make_dataset
from models import build_model, compile_model
from patch_model import PatchGate, satellite_views


def test_real_native_crops_and_training(tmp_path):
    tf.keras.backend.clear_session()
    settings = configuration(ROOT / 'patch_config.json')
    case = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    settings['data_root'] = case['data_root']
    settings['convnext_weights'] = case['weights']
    settings['ground_shape'] = settings['satellite_shape'] = [64, 64, 3]
    rows = case['targets'][:1]
    images, labels = next(iter(make_dataset(rows, settings, 'full')))
    native = tf.cast(tf.io.decode_png(tf.io.read_file(str(ROOT / settings['data_root'] / rows[0]['satellite'])),
                                    channels=3), tf.float32)
    full, patches = satellite_views(native, [64, 64])
    np.testing.assert_array_equal(images['satellite'][0], full)
    np.testing.assert_array_equal(images['satellite_patches'][0], patches)
    expected = tf.image.resize(native[:320, :320], [64, 64])
    np.testing.assert_array_equal(patches[0], expected)
    model = build_model(settings)
    compile_model(model, settings, 206)
    diagnostic = tf.keras.Model(model.inputs, model.get_layer('patch_gate').output[1])
    weights = diagnostic(images).numpy()
    assert weights.shape == (1, 4)
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-6)
    with tf.GradientTape() as tape:
        tape.watch(images['satellite_patches'])
        probability = model(images)['final']
        loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, probability))
    gradients = tape.gradient(loss, images['satellite_patches']).numpy()
    assert np.all(np.abs(gradients).sum(axis=(2, 3, 4)) > 0)
    gate = model.get_layer('patch_gate')
    initial = gate.query.kernel.numpy().copy()
    initial_strength = gate.strength.kernel.numpy().copy()
    model.run_eagerly = True
    logs = model.train_on_batch(images, {'final': labels, 'satellite_aux': labels}, return_dict=True)
    assert np.isfinite(list(logs.values())).all()
    assert np.any(initial != gate.query.kernel.numpy())
    assert np.any(initial_strength != gate.strength.kernel.numpy())
    expected = model(images, training=False)['final'].numpy()
    path = tmp_path / 'patch.h5'
    model.save_weights(str(path))
    model.load_weights(str(path))
    np.testing.assert_allclose(model(images, training=False)['final'], expected, atol=1e-6)
    wrong, _ = next(iter(make_dataset(case['targets'], settings, 'full', 'wrong')))
    paired, _ = next(iter(make_dataset(case['targets'], settings, 'full')))
    from conditions import wrong_permutation
    order = wrong_permutation(3, 42)
    np.testing.assert_array_equal(wrong['satellite_patches'], paired['satellite_patches'].numpy()[order])


def test_real_spatial_reading_and_uniform_pooling():
    case = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    path = ROOT / case['data_root'] / case['targets'][0]['satellite']
    native = tf.cast(tf.io.decode_png(tf.io.read_file(str(path)), channels=3), tf.float32)
    _, patches = satellite_views(native, [64, 64])
    tokens = tf.keras.layers.Dense(256)(tf.image.resize(patches, (2, 2)))[None]
    context = tf.reduce_mean(tokens, axis=(1, 2, 3))
    for mode in ('uniform', 'gated'):
        gate = PatchGate(mode)
        pooled, weights, strength, attention = gate([context, context, tokens])
        assert pooled.shape == (1, 256)
        assert attention.shape == (1, 16)
        assert np.all(strength.numpy() > 0) and np.all(strength.numpy() < 1)
        np.testing.assert_allclose(tf.reduce_sum(weights, axis=1), 1., atol=1e-6)
        if mode == 'gated':
            changed = gate([context + tf.one_hot([0], 256), context, tokens])[3]
            assert np.any(changed.numpy() != attention.numpy())


def test_real_overlap_coordinates():
    case = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    path = ROOT / case['data_root'] / case['targets'][0]['satellite']
    native = tf.cast(tf.io.decode_png(tf.io.read_file(str(path)), channels=3), tf.float32)
    _, patches = satellite_views(native, [320, 320])
    for index, (top, left) in enumerate(((0, 0), (0, 192), (192, 0), (192, 192))):
        np.testing.assert_array_equal(patches[index], native[top:top + 320, left:left + 320])
    np.testing.assert_array_equal(patches[0, :, 192:], patches[1, :, :128])
