import argparse
import math
from pathlib import Path
import time

import tensorflow as tf

from common import (ROOT, check_manifest_settings, configuration, load_manifest, model_fingerprints,
                    new_directory, read_json, require_compute_node, sha256, write_json)
from dataset import make_dataset, read_split
from models import VARIANTS, build_model, compile_model
from training import Checkpoints, configure_devices


def main():
    parser = argparse.ArgumentParser(description='原复现 EST 结构的验证选择与重训')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANTS, default='full')
    parser.add_argument('--stage', choices=('select', 'refit'), required=True)
    parser.add_argument('--selection-run', type=Path)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--gpus', type=int, choices=(0, 2), default=2)
    args = parser.parse_args()
    require_compute_node()
    settings = configuration(args.config)
    manifest = load_manifest(args.manifest)
    check_manifest_settings(settings, manifest)
    strategy = configure_devices(args.gpus)
    tf.keras.utils.set_random_seed(settings['seed'])
    stop_epoch = settings['epochs']
    selection_source = None
    if args.stage == 'refit':
        if args.selection_run is None:
            raise ValueError('重训需要明确的验证选择产物')
        selection = read_json(args.selection_run / 'training.json')
        if (selection['stage'] != 'select' or selection['settings'] != settings
                or selection['variant'] != args.variant or selection['model_source_sha256'] != model_fingerprints()
                or selection['manifest_sha256'] != sha256(args.manifest / 'manifest.json')
                or selection['completed_epochs'] != settings['epochs']):
            raise ValueError('验证选择产物不完整或配置不一致')
        if sha256(args.selection_run / 'selected.h5') != selection['selected_sha256']:
            raise ValueError('验证权重指纹不一致')
        stop_epoch = selection['selected_epoch']
        selection_source = sha256(args.selection_run / 'training.json')
    elif args.selection_run is not None:
        raise ValueError('选择阶段不能使用其他模型的选择产物')
    rows = read_split(args.manifest, 'train' if args.stage == 'select' else 'refit')
    training = make_dataset(rows, settings, args.variant)
    validation = make_dataset(read_split(args.manifest, 'validation'), settings, args.variant) if args.stage == 'select' else None
    steps = math.ceil(len(rows) / settings['batch_size'])
    config = {'settings': settings, 'variant': args.variant, 'stage': args.stage, 'steps': steps,
        'stop_epoch': stop_epoch, 'manifest_sha256': sha256(args.manifest / 'manifest.json'),
        'model_source_sha256': model_fingerprints(), 'selection_source': selection_source, 'gpus': args.gpus}
    output = new_directory(args.output)
    write_json(output / 'run_config.json', config)
    with strategy.scope():
        model = build_model(settings, args.variant)
        compile_model(model, settings, steps)
        checkpoint = Checkpoints(model, output, config, args.stage == 'select', args.resume_from)
    started = time.monotonic()
    if checkpoint.completed < stop_epoch:
        model.fit(training, validation_data=validation, initial_epoch=checkpoint.completed, epochs=stop_epoch,
            callbacks=[checkpoint, tf.keras.callbacks.CSVLogger(str(output / 'history.csv'))], verbose=2)
    if checkpoint.completed != stop_epoch or not checkpoint.best_file.is_file():
        raise RuntimeError('训练没有完成规定轮次')
    if int(model.optimizer.iterations.numpy()) != steps * checkpoint.completed:
        raise ValueError('更新步数与轮次不一致')
    write_json(output / 'training.json', {**config, 'completed_epochs': checkpoint.completed,
        'selected_epoch': checkpoint.best_epoch, 'selected_sha256': sha256(checkpoint.best_file),
        'best_validation_accuracy': checkpoint.best if args.stage == 'select' else None,
        'elapsed_seconds': time.monotonic() - started})


if __name__ == '__main__':
    main()
