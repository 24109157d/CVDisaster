import argparse
import math
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from common import ROOT, check_manifest_settings, configuration, image_path, load_manifest, new_directory, read_json, sha256, write_json
from dataset import make_dataset
from evaluate import parameter_fingerprint
from models import VARIANTS, build_model, compile_model, parameter_variables
from training import AccumulatingModel, Checkpoints, configure_devices


def real_inputs(cases, settings, variant='full', index=0):
    if variant not in VARIANTS:
        raise ValueError('验证模型类型无效')
    target = cases['targets'][index]
    result = {}
    for name, shape in (('ground', settings['ground_shape']), ('satellite', settings['satellite_shape'])):
        if variant == 'no_satellite' and name == 'satellite':
            continue
        image = tf.io.decode_png(tf.io.read_file(image_path(cases['data_root'], target[name])), channels=3)
        result[name] = tf.image.resize(image, shape[:2])[None]
    return result, int(target['label'])


def compare_updates(model, initial, reference, candidate):
    variables = parameter_variables(model)
    positions = {v.ref(): i for i, v in enumerate(variables)}
    records = {}
    for layer in model.layers:
        if not layer.trainable_variables:
            continue
        squared_error, squared_update, squared_roundoff = 0.0, 0.0, 0.0
        for variable in layer.trainable_variables:
            index = positions[variable.ref()]
            original = initial[index].astype(np.float64)
            update = reference[index].astype(np.float64) - original
            difference = candidate[index].astype(np.float64) - reference[index].astype(np.float64)
            squared_error += float(np.square(difference).sum())
            squared_update += float(np.square(update).sum())
            squared_roundoff += float(np.square(np.spacing(np.abs(initial[index])).astype(np.float64)).sum())
        error, update, roundoff = math.sqrt(squared_error), math.sqrt(squared_update), 8 * math.sqrt(squared_roundoff)
        tolerance = .01 * update + roundoff
        records[layer.name] = {'update_l2': update, 'difference_l2': error,
            'relative_l2': error / update if update else None, 'allowed_l2': tolerance}
        if error > tolerance:
            raise ValueError(f'{layer.name} 的累计 SGD 更新不一致')
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description='真实 CVIAN 双视角模型验证')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, choices=(0, 2), default=0)
    args = parser.parse_args(argv)
    settings, cases = configuration(args.config), read_json(args.cases)
    check_manifest_settings(settings, load_manifest(cases['manifest']))
    if sha256(Path(cases['manifest']) / 'manifest.json') != cases['manifest_sha256']:
        raise ValueError('真实验证清单指纹不一致')
    settings.update(initial_weights=cases['weights'], data_root=cases['data_root'])
    strategy = configure_devices(args.gpus)
    tf.keras.utils.set_random_seed(settings['seed'])
    started = time.monotonic()
    with strategy.scope():
        functional = build_model(settings, args.variant)
        model = AccumulatingModel(functional, len(cases['targets']), microbatch=settings['microbatch_per_replica'])
        compile_model(model, settings, 1)
    x, label = real_inputs(cases, settings, args.variant)
    observed = model(x, training=False)
    np.testing.assert_allclose(observed['base'], observed['final'], atol=1e-7)
    checks = ['real_image_forward', 'warmup_identity']
    gate_states = set()
    if args.variant == 'full':
        gate = model.get_layer('satellite_gate')
        gate.progress.assign(settings['gate_full_epoch'])
        gate_states.add(gate.progress.ref())
        other, _ = real_inputs(cases, settings, index=1)
        np.testing.assert_allclose(model(x)['base'], model({**x, 'satellite': other['satellite']})['base'], atol=1e-7)
        checks.append('base_satellite_independence')
    else:
        assert set(model.input) == {'ground'}
        assert 'sat' not in {layer.name for layer in model.layers}
        checks.append('ground_only_inputs_and_parameters')
    actual = [real_inputs(cases, settings, args.variant, index=i) for i in range(len(cases['targets']))]
    batch_x = {key: tf.concat([item[0][key] for item in actual], 0) for key in x}
    batch_y = {name: tf.constant([item[1] for item in actual], tf.int64) for name in model.output}
    before = {v.ref(): v.numpy().copy() for v in parameter_variables(model)}
    logs = model.train_on_batch(batch_x, batch_y, return_dict=True)
    if not np.isfinite(list(logs.values())).all():
        raise ValueError('真实 SGD 指标包含非有限数值')
    for name in (('svi', 'sat') if args.variant == 'full' else ('svi',)):
        if not any(not np.array_equal(before[v.ref()], v.numpy()) for v in model.get_layer(name).trainable_variables):
            raise ValueError(f'{name} 编码器没有更新')
    for v in parameter_variables(model):
        if v.ref() not in {item.ref() for item in model.trainable_variables} | gate_states:
            np.testing.assert_array_equal(before[v.ref()], v.numpy())
    if args.gpus:
        for v in model.trainable_variables:
            replicas = strategy.experimental_local_results(v)
            if len(replicas) != args.gpus:
                raise ValueError('GPU 参数副本数量不一致')
            for replica in replicas[1:]:
                np.testing.assert_allclose(replicas[0].numpy(), replica.numpy(), rtol=1e-6, atol=1e-7)
    checks.append('real_backward_and_frozen_parameters')
    output = new_directory(args.output)
    config = {'settings': settings, 'variant': args.variant, 'optimizer_steps_per_epoch': 1, 'stop_epoch': 1}
    callback = Checkpoints(model, output, config, selection=False)
    callback.on_epoch_end(0, logs)
    expected = parameter_fingerprint(model)
    model.train_on_batch(batch_x, batch_y)
    restored = new_directory(output / 'restored')
    recovery = Checkpoints(model, restored, config, selection=False, resume=output)
    if recovery.completed != 1 or int(model.optimizer.iterations.numpy()) != 1:
        raise ValueError('真实检查点轮次或 optimizer steps 不一致')
    assert parameter_fingerprint(model) == expected
    checks.append('checkpoint_roundtrip')
    dataset, _ = make_dataset(cases['manifest'], 'validation', settings, args.variant, settings['batch_size'])
    benchmark_x, benchmark_y = next(iter(dataset))
    before_validation = parameter_fingerprint(model)
    model.test_on_batch(benchmark_x, benchmark_y)
    assert parameter_fingerprint(model) == before_validation
    checks.append('validation_parameters_unchanged')
    pointer = read_json(output / 'latest/current.json')
    checkpoint = str(output / 'latest' / pointer['directory'] / 'checkpoint')
    dropout = [(layer, layer.rate) for layer in model.submodules if isinstance(layer, tf.keras.layers.Dropout)]
    for layer, _ in dropout:
        layer.rate = 0.0
    initial, reference, benchmark = [v.numpy().copy() for v in parameter_variables(model)], None, {}
    agreement = None
    for microbatch in (1, 2):
        callback.checkpoint.restore(checkpoint).assert_consumed()
        model.microbatch, model.train_function = microbatch, None
        model.train_on_batch(benchmark_x, benchmark_y)
        updated = [v.numpy().copy() for v in parameter_variables(model)]
        if reference is None:
            reference = updated
        else:
            agreement = compare_updates(model, initial, reference, updated)
        durations = []
        for _ in range(3):
            moment = time.monotonic()
            model.train_on_batch(benchmark_x, benchmark_y)
            durations.append(time.monotonic() - moment)
        benchmark[str(microbatch)] = float(np.median(durations))
    for layer, rate in dropout:
        layer.rate = rate
    checks.append('microbatch_sgd_agreement')
    write_json(output / 'verification.json', {'checks': checks, 'variant': args.variant,
        'parameters': sum(math.prod(v.shape) for v in parameter_variables(model)),
        'microbatch_seconds': benchmark, 'sgd_update_comparison': agreement,
        'elapsed_seconds': time.monotonic() - started, 'tensorflow': tf.__version__, 'gpus': args.gpus})
    print('REAL_MODEL_VERIFIED', checks, flush=True)


if __name__ == '__main__':
    main()
