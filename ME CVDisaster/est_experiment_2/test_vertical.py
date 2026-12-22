import numpy as np
import tensorflow as tf

from vertical import BASE, RowPooling, PanoramaZoom, build_model, settings
from common import check_manifest_settings, load_manifest, read_json
from dataset import author_splits, make_dataset
from models import compile_model
from run import predict, fingerprints, supervised


def real_inputs():
    config = settings()
    case = read_json(BASE / '.local-cache/model-validation-data/cases-local-20261124.json')
    config.update(data_root=case['data_root'], convnext_weights=case['weights'])
    return config, next(iter(make_dataset(case['targets'], config, 'full')))


def test_split():
    directory = BASE / '.local-cache/manifest-est626'
    check_manifest_settings(settings(), load_manifest(directory))
    assert list(map(len, author_splits(directory))) == [2472, 1649]
    assert 'est_experiment_2/vertical.py' in fingerprints()


def test_sampling():
    config, (inputs, _) = real_inputs()
    original = inputs['ground']
    sampled = PanoramaZoom(config)(original)
    assert sampled.shape == (3, 512, 1216, 3)
    core = sampled[:, 4:-4, 32:-32]
    assert core.shape[1] / 448 == core.shape[2] / 1024 == config['zoom']
    # 用独立的像素中心公式复核每一列，包含首尾跨接缝插值。
    x = (np.arange(1152) + .5) / config['zoom'] - .5
    for row in (0, 125, 251, 377, 503):
        y = np.clip((row + .5) / config['zoom'] - .5, 0, 447) + 64
        lower = int(y)
        source = original[0, :, :, 0].numpy()
        line = (1 - y % 1) * source[lower] + (y % 1) * source[min(511, lower + 1)]
        expected = np.interp(x, np.arange(1024), line, period=1024)
        np.testing.assert_allclose(core[0, row, :, 0], expected, atol=.05)
    np.testing.assert_allclose(sampled[:, 4:-4, :32], core[:, :, -32:], atol=.05)
    np.testing.assert_allclose(sampled[:, 4:-4, -32:], core[:, :, :32], atol=.05)
    rotated = PanoramaZoom(config)(tf.roll(original, 256, axis=2))
    np.testing.assert_allclose(rotated[:, 4:-4, 32:-32], tf.roll(core, 288, axis=2), atol=.05)


def test_update_and_reload(tmp_path):
    tf.keras.backend.clear_session()
    config, (images, labels) = real_inputs()
    inputs = {name: value[:1] for name, value in images.items()}
    model = build_model(config)
    pool = model.get_layer('row_pooling')
    assert isinstance(pool, RowPooling) and pool.count_params() == 16
    probe = tf.keras.Model(model.inputs, [pool.input, pool.output, model.get_layer('satellite_center').output])
    tokens, pooled, crop = probe(inputs, training=False)
    assert tokens.shape == (1, 576, 256)
    np.testing.assert_allclose(pooled, tf.reduce_mean(tokens, axis=1), atol=2e-5)
    np.testing.assert_array_equal(crop, inputs['satellite'][:, 160:352, 160:352])
    compile_model(model, config, 206)
    tracked = [pool.logits, model.get_layer('satellite_encoder').trainable_weights[0],
               model.get_layer('ground_projection').kernel]
    before = [p.numpy() for p in tracked]
    rows = read_json(BASE / '.local-cache/model-validation-data/cases-local-20261124.json')['targets']
    x, targets = next(iter(supervised(rows[:1], config)))
    logs = model.train_on_batch(x, targets, return_dict=True)
    assert 'final_accuracy' in logs and all(np.isfinite(v) for v in logs.values())
    assert all(np.any(x != y.numpy()) for x, y in zip(before, tracked))
    assert int(model.optimizer.iterations) == 1
    expected = model(inputs, training=False)
    path = str(tmp_path / 'selected.h5')
    model.save_weights(path)
    tf.keras.backend.clear_session()
    restored = build_model(config)
    restored.load_weights(path)
    actual = restored(inputs, training=False)
    for name in ('final', 'satellite_aux'):
        np.testing.assert_allclose(actual[name], expected[name], atol=1e-6)
    report, records = predict(restored, rows, config)
    assert [r['sample_id'] for r in records] == [r['sample_id'] for r in rows]
    assert np.sum(report['confusion_matrix']) == len(rows)
    assert np.sum(report['satellite_aux']['confusion_matrix']) == len(rows)
