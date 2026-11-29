import gc

import numpy as np
import pytest
import tensorflow as tf

from common import ROOT, configuration, read_json
from dataset import augment, make_dataset
from evaluate import parameter_fingerprint
from models import build_model, compile_model, output_names, parameter_variables, prediction_model
from training import AccumulatingModel, Checkpoints, configure_devices, moderate_protection
from verify_model import real_inputs


@pytest.fixture(scope='module', params=(('float32', 'full'), ('mixed_float16', 'full'), ('float32', 'no_satellite')))
def real_model(request):
    settings = configuration()
    settings['precision_policy'], variant = request.param
    if settings['precision_policy'] == 'mixed_float16' or variant == 'no_satellite':
        settings['ground_shape'], settings['satellite_shape'] = [64, 128, 3], [64, 64, 3]
    cases = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    settings.update(initial_weights=cases['weights'], data_root=cases['data_root'])
    tf.keras.utils.set_random_seed(settings['seed'])
    strategy = configure_devices(0)
    with strategy.scope():
        functional = build_model(settings, variant)
        frozen = []
        for name in (('svi', 'sat') if variant == 'full' else ('svi',)):
            encoder = functional.get_layer(name).backbone
            frozen += [v for layer in encoder.layers if not layer.trainable for v in layer.weights]
            # CPU 反向检查保留末端归一化和新增层，完整卷积训练需要计算节点。
            for layer in encoder.layers:
                layer.trainable = False
            encoder.layers[-1].trainable = True
        model = AccumulatingModel(functional, samples=3, microbatch=1)
        compile_model(model, settings, 1)
    inputs, label = real_inputs(cases, settings, variant)
    yield model, settings, cases, inputs, label, frozen
    tf.keras.backend.clear_session()
    gc.collect()


def test_real_multiscale_shapes_and_single_encoding(real_model):
    model, settings, _, inputs, _, _ = real_model
    if set(model.input) == {'ground'}:
        assert 'sat' not in {layer.name for layer in model.layers}
        assert not model.gate_names
        return
    assert set(model.input) == {'ground', 'satellite'}
    for name, shape in (('svi', settings['ground_shape']), ('sat', settings['satellite_shape'])):
        encoder = model.get_layer(name)
        assert encoder.get_input_at(0) is model.input['ground' if name == 'svi' else 'satellite']
        with pytest.raises(ValueError):
            encoder.get_input_at(1)
        actual = encoder(inputs['ground' if name == 'svi' else 'satellite'], training=False)
        assert [tuple(value.shape[1:]) for value in actual] == [
            (shape[0] // stride, shape[1] // stride, channels) for stride, channels in ((8, 192), (16, 384), (32, 768))]
    satellite_size = settings['satellite_shape'][0]
    tokens = (satellite_size // 16) ** 2 + (satellite_size // 64) ** 2
    assert model.get_layer('satellite_tokens').output.shape[1:] == (tokens, settings['stage_dimension'])


def test_real_ground_summary_uses_pretrained_stage_four():
    settings = configuration()
    settings.update(ground_shape=[64, 128, 3], satellite_shape=[64, 64, 3])
    cases = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    settings.update(initial_weights=cases['weights'], data_root=cases['data_root'])
    functional = build_model(settings, 'no_satellite')
    inputs, _ = real_inputs(cases, settings, 'no_satellite')
    features = functional.get_layer('svi')(inputs['ground'], training=False)
    summary = functional.get_layer('ground_summary')
    assert float(summary.multiscale_strength) == pytest.approx(0.1)
    summary.multiscale_strength.assign(0.0)
    expected = summary.norm(summary.base_norm(summary.base_projection(
        tf.reduce_mean(features[2], axis=[1, 2]))))
    np.testing.assert_allclose(summary(features), expected, atol=1e-6)
    summary.multiscale_strength.assign(0.1)
    assert not np.allclose(summary(features), expected, atol=1e-6)
    tf.keras.backend.clear_session()
    gc.collect()


def test_real_probability_gate_and_satellite_replacement(real_model):
    model, settings, cases, inputs, _, _ = real_model
    if set(model.input) == {'ground'}:
        observed = model(inputs, training=False)
        np.testing.assert_array_equal(observed['base'], observed['final'])
        assert set(observed) == set(output_names('no_satellite'))
        np.testing.assert_allclose(tf.reduce_sum(observed['final'], -1), [1.0], atol=1e-6)
        return
    gate = model.get_layer('satellite_gate')
    gate.progress.assign(0)
    before = model(inputs, training=False)
    assert set(before) == set(output_names())
    assert 'context_aux' not in before
    np.testing.assert_allclose(before['base'], before['final'], atol=1e-7)
    gate.progress.assign(settings['gate_full_epoch'])
    other, _ = real_inputs(cases, settings, index=1)
    observed = model(inputs, training=False)
    replaced = model({**inputs, 'satellite': other['satellite']}, training=False)
    np.testing.assert_allclose(observed['base'], replaced['base'], atol=1e-7)
    changed_ground = model({**inputs, 'ground': other['ground']}, training=False)
    np.testing.assert_allclose(observed['satellite_aux'], changed_ground['satellite_aux'], atol=1e-7)
    # 使用真实图片检查独立卫星监督能传递到卫星编码器。
    with tf.GradientTape() as tape:
        prediction = model(inputs, training=False)['satellite_aux']
        loss = -tf.math.log(prediction[0, int(cases['targets'][0]['label'])])
    gradients = tape.gradient(loss, model.get_layer('sat').trainable_variables)
    assert all(value is not None for value in gradients)
    assert any(float(tf.norm(value)) > 0 for value in gradients)
    for probability in observed.values():
        assert probability.shape == (1, 3)
        assert np.isfinite(probability.numpy()).all()
        np.testing.assert_allclose(tf.reduce_sum(probability, -1), [1.0], atol=1e-6)
    routed_inputs = tf.keras.Model(model.input, gate.input)(inputs, training=False)
    assert len(routed_inputs) == 2
    reference = tf.Variable(routed_inputs[0])
    with tf.GradientTape() as tape:
        routed = gate([reference, *routed_inputs[1:]])
    assert tape.gradient(routed, reference) is None
    diagnostic = prediction_model(model)(inputs, training=False)
    assert diagnostic['satellite_gate_value'].shape == (1, 3)
    assert diagnostic['satellite_attention_entropy'].shape == (1, 1)


def test_real_dataloader_conditions_and_training_epochs(real_model):
    model, settings, cases, _, _, _ = real_model
    ids = [item['sample_id'] for item in cases['targets']]
    variant = 'full' if 'satellite' in model.input else 'no_satellite'
    for condition in ('paired', 'wrong', 'noise', 'gaussian', 'zero'):
        data, rows = make_dataset(cases['manifest'], 'train', settings, variant, 3,
                                  condition=condition, sample_ids=ids)
        x, y = next(iter(data))
        assert set(x) == set(model.input)
        assert set(y) == set(output_names(variant))
        np.testing.assert_array_equal(y['final'], [int(row['label']) for row in rows])
        assert all(np.isfinite(value.numpy()).all() for value in x.values())
    first, _ = make_dataset(cases['manifest'], 'train', settings, variant, 3, sample_ids=ids,
                            training=True, start_epoch=0, end_epoch=2)
    second, _ = make_dataset(cases['manifest'], 'train', settings, variant, 3, sample_ids=ids,
                             training=True, start_epoch=0, end_epoch=2)
    first, second = list(first), list(second)
    assert len(first) == len(second) == 2
    for (x, y), (other_x, other_y) in zip(first, second):
        for name in x:
            np.testing.assert_array_equal(x[name], other_x[name])
            assert 0 <= float(tf.reduce_min(x[name])) <= float(tf.reduce_max(x[name])) <= 255
        np.testing.assert_array_equal(y['final'], other_y['final'])
    assert not np.array_equal(first[0][0]['ground'], first[1][0]['ground'])
    resumed, _ = make_dataset(cases['manifest'], 'train', settings, variant, 3, sample_ids=ids,
                              training=True, start_epoch=1, end_epoch=2)
    resumed_x, resumed_y = next(iter(resumed))
    np.testing.assert_array_equal(first[1][0]['ground'], resumed_x['ground'])
    np.testing.assert_array_equal(first[1][1]['final'], resumed_y['final'])


def test_real_horizontal_flip_preserves_pixels_and_repeats():
    settings = configuration()
    settings.update(brightness_delta=0.0, contrast_lower=1.0, contrast_upper=1.000001)
    cases = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    settings['data_root'] = cases['data_root']
    inputs, _ = real_inputs(cases, settings)
    sample_id = int(cases['targets'][0]['sample_id'])
    for modality, name in enumerate(('ground', 'satellite')):
        image = inputs[name][0]
        flipped = tf.image.flip_left_right(image)
        outcomes = []
        for epoch in range(16):
            result = augment(image, sample_id, epoch, settings, modality)
            repeated = augment(image, sample_id, epoch, settings, modality)
            np.testing.assert_array_equal(result, repeated)
            if np.allclose(result, image, atol=1e-3):
                outcomes.append(0)
            else:
                np.testing.assert_allclose(result, flipped, atol=1e-3)
                outcomes.append(1)
        assert set(outcomes) == {0, 1}


def test_real_training_validation_and_checkpoint(real_model, tmp_path_factory):
    model, settings, _, inputs, label, frozen = real_model
    y = {name: tf.constant([label], tf.int64) for name in model.output}
    frozen_values = [v.numpy().copy() for v in frozen]
    before = parameter_fingerprint(model)
    logs = model.train_on_batch(inputs, y, return_dict=True)
    assert np.isfinite(list(logs.values())).all()
    assert int(model.optimizer.iterations.numpy()) == 1
    assert parameter_fingerprint(model) != before
    for variable, expected in zip(frozen, frozen_values):
        np.testing.assert_array_equal(variable, expected)
    for name in ('kernel_l2_loss', 'moderate_protection_loss', 'total_objective'):
        assert name in logs
    assert logs['kernel_l2_loss'] > 0
    output = tmp_path_factory.mktemp('c')
    variant = 'full' if 'satellite' in model.input else 'no_satellite'
    config = {'settings': settings, 'variant': variant, 'optimizer_steps_per_epoch': 1, 'stop_epoch': 1}
    callback = Checkpoints(model, output, config, selection=False)
    callback.on_epoch_end(0, logs)
    expected = parameter_fingerprint(model)
    model.train_on_batch(inputs, y)
    restored = tmp_path_factory.mktemp('r')
    recovery = Checkpoints(model, restored, config, selection=False, resume=output)
    assert recovery.completed == 1 and int(model.optimizer.iterations.numpy()) == 1
    assert parameter_fingerprint(model) == expected
    before = parameter_fingerprint(model)
    metrics = model.test_on_batch(inputs, y, return_dict=True)
    assert np.isfinite(list(metrics.values())).all()
    assert all(name in metrics for name in ('base_moderate_recall', 'base_moderate_f1',
                                            'final_moderate_recall', 'final_moderate_f1'))
    assert parameter_fingerprint(model) == before
    assert int(model.optimizer.iterations.numpy()) == 1
    model.load_weights(str(output / 'selected.h5'))
    assert parameter_fingerprint(model) == expected


def test_real_backbone_update_at_reduced_resolution():
    settings = configuration()
    settings.update(precision_policy='float32', ground_shape=[64, 128, 3], satellite_shape=[64, 64, 3])
    cases = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    settings.update(initial_weights=cases['weights'], data_root=cases['data_root'])
    tf.keras.utils.set_random_seed(settings['seed'])
    strategy = configure_devices(0)
    with strategy.scope():
        functional = build_model(settings)
        for name, first in (('svi', settings['ground_trainable_from_stage']),
                            ('sat', settings['satellite_trainable_from_stage'])):
            backbone = functional.get_layer(name).backbone
            for stage in range(4):
                assert backbone.get_layer(f'convnext_tiny_stage_{stage}_block_0_depthwise_conv').trainable == (stage + 1 >= first)
        model = AccumulatingModel(functional, samples=1, microbatch=1)
        compile_model(model, settings, 1)
        model.run_eagerly = True
    inputs, label = real_inputs(cases, settings)
    before = {v.ref(): v.numpy().copy() for v in parameter_variables(model)}
    trainable = {v.ref() for v in model.trainable_variables}
    y = {name: tf.constant([label], tf.int64) for name in model.output}
    logs = model.train_on_batch(inputs, y, return_dict=True)
    assert np.isfinite(list(logs.values())).all()
    for name in ('svi', 'sat'):
        assert any(not np.array_equal(before[v.ref()], v.numpy()) for v in model.get_layer(name).trainable_variables)
    for v in parameter_variables(model):
        if v.ref() not in trainable:
            np.testing.assert_array_equal(v, before[v.ref()])
    assert int(model.optimizer.iterations.numpy()) == 1
    tf.keras.backend.clear_session()
    gc.collect()
