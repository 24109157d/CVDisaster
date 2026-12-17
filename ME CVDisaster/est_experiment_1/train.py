import argparse
import math
from pathlib import Path
import time

import tensorflow as tf

from common import (ROOT, check_manifest_settings, configuration, load_manifest, model_fingerprints,
                    new_directory, require_compute_node, sha256, write_json)
from dataset import author_splits, make_dataset
from models import VARIANTS, build_model, compile_model
from training import Checkpoints, configure_devices


def main():
    parser = argparse.ArgumentParser(description='使用作者评价流程训练 EST 双视角与单视角模型')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANTS, default='full')
    parser.add_argument('--fusion-reader', choices=('global', 'joint', 'none'))
    parser.add_argument('--stage', choices=('author',), default='author')
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--gpus', type=int, choices=(0, 2), default=2)
    args = parser.parse_args()
    require_compute_node()
    settings = configuration(args.config)
    if args.fusion_reader is not None:
        if settings['architecture_version'] != 'est_4490600_base' or args.variant != 'full':
            raise ValueError('卫星读取方式仅适用于 ConvNeXt 双视角模型')
        settings['fusion_reader'] = args.fusion_reader
    manifest = load_manifest(args.manifest)
    check_manifest_settings(settings, manifest)
    strategy = configure_devices(args.gpus)
    stop_epoch = settings['epochs']
    selection_source = None
    rows, held = author_splits(args.manifest)
    training = make_dataset(rows, settings, args.variant)
    validation = make_dataset(held, settings, args.variant)
    restored = settings['architecture_version'] in ('est_4490600_base', 'est_patch_gate')
    if restored:
        names = ('final', 'satellite_aux') if args.variant == 'full' else ('final',)
        training = training.map(lambda x, y: (x, {name: y for name in names}))
        validation = validation.map(lambda x, y: (x, {name: y for name in names}))
    steps = math.ceil(len(rows) / settings['batch_size'])
    config = {'settings': settings, 'variant': args.variant, 'stage': args.stage, 'steps': steps,
        'stop_epoch': stop_epoch, 'manifest_sha256': sha256(args.manifest / 'manifest.json'),
        'model_source_sha256': model_fingerprints(), 'selection_source': selection_source, 'gpus': args.gpus,
        'training_seed': None, 'train_count': len(rows), 'held_count': len(held),
        'evaluation_protocol': 'author_holdout', 'selection_metric': 'val_final_accuracy' if restored else 'val_accuracy'}
    output = new_directory(args.output)
    write_json(output / 'run_config.json', config)
    with strategy.scope():
        model = build_model(settings, args.variant)
        if any(not layer.trainable for layer in model.submodules if layer.weights):
            raise ValueError('正式训练要求全部编码层参与训练')
        compile_model(model, settings, steps)
        checkpoint = Checkpoints(model, output, config, True, args.resume_from)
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
        'best_validation_accuracy': checkpoint.best,
        'elapsed_seconds': time.monotonic() - started})


if __name__ == '__main__':
    main()
