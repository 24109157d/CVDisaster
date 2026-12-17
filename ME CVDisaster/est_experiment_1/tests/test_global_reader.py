import numpy as np
import tensorflow as tf

from common import ROOT, configuration, read_json
from dataset import author_splits, make_dataset
from models import build_model, compile_model
from training import Checkpoints


def real_inputs():
    settings = configuration()
    settings['convnext_weights'] = str(ROOT / '.local-cache/pretrained/convnext_tiny_notop.h5')
    settings['ground_shape'], settings['satellite_shape'] = [224, 448, 3], [224, 224, 3]
    case = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    settings['data_root'] = case['data_root']
    images, labels = next(iter(make_dataset(case['targets'], settings, 'full')))
    return settings, images, labels


def test_author_targets_and_order():
    train, held = author_splits(ROOT / '.local-cache/manifest-est626')
    assert len(train) == 2472 and len(held) == 1649


def test_full_training_and_selected_weights(tmp_path):
    tf.keras.backend.clear_session()
    settings, images, labels = real_inputs()
    model = build_model(settings)
    assert set(model.input_names) == {'ground', 'satellite'}
    assert all(layer.trainable for layer in model.submodules if layer.weights)
    compile_model(model, settings, 206)
    layers = [model.get_layer(name) for name in ('convnext_tiny', 'satellite_encoder', 'satellite_modulation')]
    variables = [layer.trainable_variables[0] for layer in layers[:2]]
    variables.append(layers[2].reader.trainable_variables[0])
    initial = [value.numpy().copy() for value in variables]
    targets = {'final': labels, 'satellite_aux': labels}
    for _ in range(2):
        logs = model.train_on_batch(images, targets, return_dict=True)
        assert np.isfinite(list(logs.values())).all()
    for before, variable in zip(initial, variables):
        assert np.any(before != variable.numpy())
    probability = model(images, training=False)['final'].numpy()
    np.testing.assert_allclose(probability.sum(axis=1), 1., atol=1e-6)
    # 使用真实预测产生选择指标，检查选定权重能完整保存与读取。
    config = {'steps': 2, 'stop_epoch': 1, 'selection_metric': 'val_final_accuracy'}
    checkpoint = Checkpoints(model, tmp_path, config, True)
    checkpoint.on_epoch_begin(0)
    score = float(np.mean(probability.argmax(axis=1) == labels.numpy()))
    checkpoint.on_epoch_end(0, {'val_final_accuracy': score})
    assert checkpoint.best_epoch == 1 and checkpoint.completed == 1
    del model
    tf.keras.backend.clear_session()
    restored = build_model(settings)
    restored.load_weights(str(tmp_path / 'selected.h5'))
    np.testing.assert_allclose(restored(images, training=False)['final'], probability, atol=1e-6)


def test_independent_ground_training():
    tf.keras.backend.clear_session()
    settings, images, labels = real_inputs()
    model = build_model(settings, 'ground')
    assert model.input_names == ['ground']
    assert set(model.output_names) == {'final'}
    compile_model(model, settings, 206)
    variable = model.get_layer('convnext_tiny').trainable_variables[0]
    initial = variable.numpy().copy()
    logs = model.train_on_batch({'ground': images['ground']}, {'final': labels}, return_dict=True)
    assert np.isfinite(list(logs.values())).all()
    assert np.any(initial != variable.numpy())


def test_global_reader_excludes_local_tokens():
    from restored import spatial_encoder, token_head

    tf.keras.backend.clear_session()
    settings, images, _ = real_inputs()
    encoder = spatial_encoder(settings, 'satellite')
    features = encoder(images['satellite'], training=False)
    ground = encoder(tf.image.resize(images['ground'], (224, 224)), training=False)
    inputs = [tf.keras.Input(value.shape[1:]) for value in (ground, features, features)]
    outputs = token_head(inputs[0], inputs[1:], fusion_reader='global')
    model = tf.keras.Model(inputs, outputs)
    modulation = model.get_layer('satellite_modulation')
    assert modulation.input[1].shape[1] == 9
    assert model.get_layer('satellite_context_norm').input.shape[-1] == 256
    # 读取的源张量来自完整卫星分支；中心分支仍影响最终分类。
    source = tf.keras.Model(inputs[:2], modulation.input[1])
    assert source([ground, features]).shape[1] == 9
    correct = model([ground, features, features], training=False)['final']
    changed = model([ground, features, tf.reverse(features, axis=[0])], training=False)['final']
    assert np.any(correct.numpy() != changed.numpy())
    joint_outputs = token_head(inputs[0], inputs[1:], fusion_reader='joint')
    joint = tf.keras.Model(inputs, joint_outputs)
    for layer in joint.layers:
        if layer.weights:
            layer.set_weights(model.get_layer(layer.name).get_weights())
    assert joint.count_params() == model.count_params()
    np.testing.assert_allclose(joint([ground, features, features], training=False)['final'], correct, atol=1e-6)


def test_full_resolution_forward():
    tf.keras.backend.clear_session()
    settings, _, _ = real_inputs()
    settings['ground_shape'], settings['satellite_shape'] = [512, 1024, 3], [512, 512, 3]
    case = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    images, _ = next(iter(make_dataset(case['targets'][:1], settings, 'full')))
    model = build_model(settings)
    probability = model(images, training=False)['final'].numpy()
    assert probability.shape == (1, 3) and np.isfinite(probability).all()
    np.testing.assert_allclose(probability.sum(axis=1), 1., atol=1e-6)
    modulation = model.get_layer('satellite_modulation')
    assert modulation.input[0].shape[1] == 512
    assert modulation.input[1].shape[1] == 64
