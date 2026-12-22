import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from vertical import BASE, ROOT, build_model, settings
from common import (check_manifest_settings, load_manifest, model_fingerprints, new_directory,
                    read_json, require_compute_node, sha256, write_csv, write_json)
from dataset import author_splits, make_dataset
from models import compile_model
from training import Checkpoints, configure_devices
from evaluate import metrics
from prepare import spatial_groups
from compare_runs import compare


def fingerprints():
    files = {key: digest for key, digest in model_fingerprints().items() if key != 'train.py'}
    files.update({name: sha256(BASE / name) for name in
                  ('prepare.py', 'analysis.py', 'compare_runs.py', 'conditions.py')})
    files.update({'est_experiment_2/' + name: sha256(ROOT / name)
                  for name in ('vertical.py', 'run.py', 'config.json')})
    return files


def supervised(rows, config):
    return make_dataset(rows, config, 'full').map(
        lambda x, y: (x, {'final': y, 'satellite_aux': y}))


def train(args, config, strategy, rows, held):
    steps = len(rows) // config['batch_size']
    if steps != 206 or len(rows) != 2472 or len(held) != 1649:
        raise ValueError('作者划分数量或更新次数错误')
    run = dict(settings=config, variant='full', stage='author', steps=steps, stop_epoch=config['epochs'],
               manifest_sha256=sha256(args.manifest / 'manifest.json'), model_source_sha256=fingerprints(),
               gpus=2, training_seed=None, train_count=len(rows), held_count=len(held),
               evaluation_protocol='author_holdout', selection_metric='val_final_accuracy')
    out = new_directory(args.run)
    write_json(out / 'run_config.json', run)
    training, validation = supervised(rows, config), supervised(held, config)
    with strategy.scope():
        model = build_model(config)
        if any(not layer.trainable for layer in model.submodules if layer.weights):
            raise ValueError('存在未参与训练的编码层')
        compile_model(model, config, steps)
        checkpoint = Checkpoints(model, out, run, True, args.resume_from)
    start = time.monotonic()
    model.fit(training, validation_data=validation, initial_epoch=checkpoint.completed,
              epochs=config['epochs'], verbose=2, callbacks=[
                  checkpoint, tf.keras.callbacks.CSVLogger(str(out / 'history.csv'))])
    if checkpoint.completed != 200 or int(model.optimizer.iterations.numpy()) != 41200:
        raise RuntimeError('训练轮数或更新次数不符')
    write_json(out / 'training.json', dict(run, completed_epochs=checkpoint.completed,
               selected_epoch=checkpoint.best_epoch, selected_sha256=sha256(checkpoint.best_file),
               best_validation_accuracy=checkpoint.best, elapsed_seconds=time.monotonic() - start))


def predict(model, rows, config):
    frame = pd.DataFrame(rows)
    frame[['longitude', 'latitude']] = frame[['longitude', 'latitude']].astype(float)
    groups = spatial_groups(frame)
    labels = np.array([int(row['label']) for row in rows])
    final, auxiliary, actual = [], [], []
    for images, batch_labels in make_dataset(rows, config, 'full'):
        outputs = model(images, training=False)
        final.append(outputs['final'].numpy())
        auxiliary.append(outputs['satellite_aux'].numpy())
        actual.append(batch_labels.numpy())
    np.testing.assert_array_equal(np.concatenate(actual), labels)
    probability = np.concatenate(final)
    report = metrics(labels, probability)
    report['satellite_aux'] = metrics(labels, np.concatenate(auxiliary))
    records = []
    for row, group, value in zip(rows, groups, probability, strict=True):
        records.append(dict(sample_id=row['sample_id'], label=int(row['label']), sequence=row['sequence'],
                            spatial_group=int(group), training_seed=-1, split_seed=626, variant='full',
                            condition='paired', condition_seed=42, prediction=int(value.argmax()),
                            p0=float(value[0]), p1=float(value[1]), p2=float(value[2])))
    return report, records


def evaluate(args, config, strategy, held):
    run = read_json(args.run / 'training.json')
    path = args.run / 'selected.h5'
    if (run['settings'] != config or run['completed_epochs'] != 200 or run['model_source_sha256'] != fingerprints()
            or run['manifest_sha256'] != sha256(args.manifest / 'manifest.json')
            or run['selected_sha256'] != sha256(path)):
        raise ValueError('评价配置、源码、清单或权重不一致')
    with strategy.scope():
        model = build_model(config)
        model.load_weights(str(path))
    report, records = predict(model, held, config)
    np.testing.assert_allclose(report['accuracy'], run['best_validation_accuracy'], rtol=0, atol=1e-6)
    output = new_directory(args.run / 'evaluation')
    weights = tf.nn.softmax(model.get_layer('row_pooling').logits).numpy().tolist()
    write_csv(output / 'predictions.csv', records)
    write_json(output / 'result.json', dict(run=run, metrics={'paired_42': report}, row_weights=weights))
    comparison, cases = compare(BASE / 'results/4775656', output, config['bootstrap_repetitions'])
    write_json(output / 'comparison.json', comparison)
    write_csv(output / 'cases.csv', cases.to_dict('records'))
    print(report, weights, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='EST 实验二训练和最佳权重评价')
    parser.add_argument('action', choices=['train', 'evaluate'])
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args()
    require_compute_node()
    config = settings()
    check_manifest_settings(config, load_manifest(args.manifest))
    reference = read_json(BASE / 'results/4775656/training.json')
    if sha256(args.manifest / 'manifest.json') != reference['manifest_sha256']:
        raise ValueError('正式清单与 4775656 不一致')
    rows, held = author_splits(args.manifest)
    strategy = configure_devices(2)
    if args.action == 'train':
        train(args, config, strategy, rows, held)
    else:
        evaluate(args, config, strategy, held)
