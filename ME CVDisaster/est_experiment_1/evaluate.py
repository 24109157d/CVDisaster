import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss

from common import (check_manifest_settings, load_manifest, model_fingerprints, new_directory,
                    read_json, require_compute_node, sha256, write_csv, write_json)
from dataset import author_splits, make_dataset
from models import build_model
from prepare import spatial_groups
from training import configure_devices


def metrics(labels, probability):
    probability = np.asarray(probability)
    if probability.shape != (len(labels), 3) or not np.isfinite(probability).all():
        raise ValueError('预测概率无效')
    np.testing.assert_allclose(probability.sum(axis=1), 1., atol=1e-5)
    if (probability < 0).any() or (probability > 1).any():
        raise ValueError('预测概率超出范围')
    predicted = probability.argmax(axis=1)
    report = classification_report(labels, predicted, labels=[0, 1, 2], output_dict=True, zero_division=0)
    return {'accuracy': float(accuracy_score(labels, predicted)), 'macro_f1': report['macro avg']['f1-score'],
        'report': report, 'confusion_matrix': confusion_matrix(labels, predicted, labels=[0, 1, 2]).tolist(),
        'nll': float(log_loss(labels, probability, labels=[0, 1, 2]))}


def main():
    parser = argparse.ArgumentParser(description='原复现 EST 结构的固定权重评价')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, choices=(0, 2), default=2)
    args = parser.parse_args()
    require_compute_node()
    run = read_json(args.run / 'training.json')
    if run['stage'] != 'author' or run['completed_epochs'] != run['stop_epoch']:
        raise ValueError('评价需要完成作者流程训练')
    if (run['manifest_sha256'] != sha256(args.manifest / 'manifest.json')
            or run['model_source_sha256'] != model_fingerprints()):
        raise ValueError('评价源码或数据与训练不一致')
    weights = args.run / 'selected.h5'
    if sha256(weights) != run['selected_sha256']:
        raise ValueError('评价权重指纹不一致')
    settings = run['settings']
    check_manifest_settings(settings, load_manifest(args.manifest))
    strategy = configure_devices(args.gpus)
    with strategy.scope():
        model = build_model(settings, run['variant'])
        model.load_weights(str(weights))
        diagnostic = (tf.keras.Model(model.inputs, model.get_layer('patch_gate').output[1:3])
                      if settings['architecture_version'] == 'est_patch_gate' else None)
    _, rows = author_splits(args.manifest)
    coordinates = pd.DataFrame(rows)
    coordinates[['longitude', 'latitude']] = coordinates[['longitude', 'latitude']].astype(float)
    for row, group in zip(rows, spatial_groups(coordinates)):
        row['spatial_group'] = int(group)
    labels = np.array([int(row['label']) for row in rows])
    conditions = [('paired', 42)]
    if run['variant'] == 'full':
        conditions += [('zero', 42)] + [(name, seed) for name in ('wrong', 'noise', 'gaussian') for seed in range(42, 47)]
    output = new_directory(args.output)
    summary, records = {}, []
    for condition, seed in conditions:
        data = make_dataset(rows, settings, run['variant'], condition, seed)
        outputs = [model(x, training=False) for x, _ in data]
        probability = np.concatenate([(value['final'] if isinstance(value, dict) else value).numpy() for value in outputs])
        diagnostics = [diagnostic(x, training=False) for x, _ in data] if diagnostic is not None else None
        patch_weights = np.concatenate([item[0].numpy() for item in diagnostics]) if diagnostics else None
        local_strength = np.concatenate([item[1].numpy() for item in diagnostics]) if diagnostics else None
        summary[f'{condition}_{seed}'] = metrics(labels, probability)
        if isinstance(outputs[0], dict) and 'satellite_aux' in outputs[0]:
            auxiliary = np.concatenate([value['satellite_aux'].numpy() for value in outputs])
            summary[f'{condition}_{seed}']['satellite_aux'] = metrics(labels, auxiliary)
        for index, (row, label, value) in enumerate(zip(rows, labels, probability)):
            records.append({'sample_id': row['sample_id'], 'label': int(label), 'sequence': row['sequence'],
                'spatial_group': row['spatial_group'],
                'training_seed': -1, 'split_seed': settings['split_seed'],
                'variant': run['variant'], 'condition': condition,
                'condition_seed': seed, 'prediction': int(value.argmax()),
                **{f'p{i}': float(value[i]) for i in range(3)}})
            if patch_weights is not None:
                records[-1].update({f'patch_weight_{i}': float(patch_weights[index, i]) for i in range(4)})
                records[-1]['local_strength'] = float(local_strength[index, 0])
    write_csv(output / 'predictions.csv', records)
    write_json(output / 'result.json', {'run': run, 'metrics': summary})


if __name__ == '__main__':
    main()
