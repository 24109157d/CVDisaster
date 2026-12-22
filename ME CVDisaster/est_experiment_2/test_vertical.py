import numpy as np
import tensorflow as tf

from vertical import BASE, RowPooling, VerticalSampling, build_model, row_positions, settings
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
    pos = row_positions(config)
    assert pos.min() == 64 and pos.max() == 511 and np.all(np.diff(pos) > 0)
    np.testing.assert_array_equal(np.histogram(pos + .5, bins=config['source_edges'])[0], [40, 144, 192, 136])
    original = inputs['ground']
    sampled = VerticalSampling(config)(original)
    assert sampled.shape == (3, 512, 1024, 3)
    for column in (0, 511, 1023):
        expected = np.interp(pos, np.arange(512), original[0, :, column, 0].numpy())
        np.testing.assert_allclose(sampled[0, :, column, 0], expected, atol=3e-5)
    np.testing.assert_array_equal(sampled[:, -1], original[:, -1])


def test_update_and_reload(tmp_path):
    tf.keras.backend.clear_session()
    config, (images, labels) = real_inputs()
    inputs = {name: value[:1] for name, value in images.items()}
    model = build_model(config)
    pool = model.get_layer('row_pooling')
    assert isinstance(pool, RowPooling) and pool.count_params() == 16
    probe = tf.keras.Model(model.inputs, [pool.input, pool.output, model.get_layer('satellite_center').output])
    tokens, pooled, crop = probe(inputs, training=False)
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
