import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss

from common import (check_manifest_settings, environment, load_manifest, model_fingerprints, new_directory,
                    read_json, require_compute_node, sha256, write_csv, write_json)
from conditions import gaussian_image, noise_fingerprint, wrong_permutation
from dataset import make_dataset, read_split
from models import build_model, parameter_variables, prediction_model
from training import configure_devices


def metrics(labels, probabilities):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    if probabilities.shape != (len(labels), 3) or not np.isfinite(probabilities).all():
        raise ValueError('分类概率形状或数值无效')
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError('分类概率超出 [0,1]')
    predicted = probabilities.argmax(axis=1)
    report = classification_report(labels, predicted, labels=[0, 1, 2], output_dict=True, zero_division=0)
    return {'count': len(labels), 'accuracy': float(accuracy_score(labels, predicted)),
            'macro_f1': report['macro avg']['f1-score'], 'report': report,
            'confusion_matrix': confusion_matrix(labels, predicted, labels=[0, 1, 2]).tolist(),
            'nll': float(log_loss(labels, probabilities, labels=[0, 1, 2]))}


def correction_metrics(labels, before, after):
    from analysis import net_benefit
    first, second = before.argmax(axis=1), after.argmax(axis=1)
    return {'all': net_benefit(first == labels, second == labels),
            'by_class': {str(label): net_benefit(first[labels == label] == label, second[labels == label] == label)
                         for label in range(3) if np.any(labels == label)}}


def parameter_fingerprint(model):
    digest = hashlib.sha256()
    for variable in parameter_variables(model):
        value = variable.numpy()
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def predict(model, dataset):
    outputs, labels = {name: [] for name in model.output}, []
    for x, y in dataset:
        prediction = model.predict_on_batch(x)
        for name in outputs:
            outputs[name].append(prediction[name])
        labels.append(y['final'].numpy())
    return np.concatenate(labels), {name: np.concatenate(parts) for name, parts in outputs.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description='固定 EST 权重的卫星替换评价')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, choices=(0, 2), default=2)
    args = parser.parse_args(argv)
    require_compute_node()
    run = read_json(args.run / 'training.json')
    if run['stage'] != 'refit' or run['completed_epochs'] != run['stop_epoch']:
        raise ValueError('正式测试要求完成完整训练集合重训')
    if run['manifest_sha256'] != sha256(args.manifest / 'manifest.json') or run['model_source_sha256'] != model_fingerprints():
        raise ValueError('评价与训练的固定划分或源码不一致')
    settings = run['settings']
    check_manifest_settings(settings, load_manifest(args.manifest))
    checkpoint = args.run / 'selected.h5'
    if sha256(checkpoint) != run['selected_sha256']:
        raise ValueError('选定权重指纹不一致')
    strategy = configure_devices(args.gpus)
    with strategy.scope():
        model = build_model(settings, run['variant'])
        model.load_weights(str(checkpoint))
        inference = prediction_model(model)
    before = parameter_fingerprint(model)
    output = new_directory(args.output)
    write_json(output / 'environment.json', environment(None if argv is None else [str(Path(__file__).resolve()), *argv]))
    targets = read_split(args.manifest, 'test')
    conditions = [('paired', 42), ('zero', 42)] + [
        (condition, seed) for condition in ('wrong', 'noise', 'gaussian') for seed in range(42, 47)]
    if run['variant'] == 'no_satellite':
        conditions = [('paired', 42)]
    records, summary, paired = [], {}, None
    started = time.monotonic()
    for condition, seed in conditions:
        dataset, rows = make_dataset(args.manifest, 'test', settings, run['variant'], settings['batch_size'], condition, seed)
        labels, observed = predict(inference, dataset)
        if len(labels) != len(targets):
            raise ValueError('正式测试未覆盖全部目标')
        np.testing.assert_array_equal(labels, [int(row['label']) for row in rows])
        final, base = observed['final'], observed['base']
        if condition == 'paired':
            paired = final.copy()
        if paired is None:
            raise ValueError('卫星替换评价必须从正确配对开始')
        key = f'{condition}_{seed}'
        summary[key] = metrics(labels, final)
        summary[key]['base'] = metrics(labels, base)
        if 'context_aux' in observed:
            summary[key]['context_aux'] = metrics(labels, observed['context_aux'])
        if 'satellite_aux' in observed:
            summary[key]['satellite_aux'] = metrics(labels, observed['satellite_aux'])
        summary[key]['satellite_net_benefit'] = correction_metrics(labels, base, final)
        summary[key]['satellite_input_diagnostic'] = {
            'changed_predictions': int(np.count_nonzero(final.argmax(axis=1) != paired.argmax(axis=1))),
            'maximum_probability_change': float(np.abs(final - paired).max()),
            'mean_probability_change': float(np.abs(final - paired).mean())}
        if 'satellite_gate_value' in observed:
            summary[key]['routing_by_class'] = {str(label): observed['satellite_gate_value'][labels == label].mean(axis=0).tolist()
                                               for label in range(3) if np.any(labels == label)}
        permutation = wrong_permutation(len(rows), seed) if condition == 'wrong' else np.arange(len(rows))
        for index, row in enumerate(rows):
            noise_hash = ''
            if condition == 'noise':
                noise_hash = noise_fingerprint(row['sample_id'], seed, settings['satellite_shape'])
            elif condition == 'gaussian':
                noise_hash = hashlib.sha256(gaussian_image(row['sample_id'], seed,
                    settings['satellite_shape']).astype('<f4').tobytes()).hexdigest()
            records.append({'sample_id': row['sample_id'], 'label': int(labels[index]), 'sequence': row['sequence'],
                'spatial_group': row.get('spatial_group', ''), 'condition': condition, 'condition_seed': seed,
                'training_seed': run['seed'], 'variant': run['variant'], 'prediction_schema': settings['architecture_version'],
                'training_objective_version': settings['training_objective_version'], 'noise_sha256': noise_hash,
                'satellite': rows[permutation[index]]['satellite'] if condition in ('paired', 'wrong') else '',
                'prediction': int(final[index].argmax()), 'base_prediction': int(base[index].argmax()),
                **{f'p{c}': float(final[index, c]) for c in range(3)},
                **{f'base_p{c}': float(base[index, c]) for c in range(3)},
                **({f'satellite_aux_p{c}': float(observed['satellite_aux'][index, c]) for c in range(3)}
                   if 'satellite_aux' in observed else {}),
                **({f'context_aux_p{c}': float(observed['context_aux'][index, c]) for c in range(3)}
                   if 'context_aux' in observed else {}),
                **({f'satellite_gate_{c}': float(observed['satellite_gate_value'][index, c]) for c in range(3)}
                   if 'satellite_gate_value' in observed else {}),
                **({'satellite_attention_entropy': float(observed['satellite_attention_entropy'][index, 0])}
                   if 'satellite_attention_entropy' in observed else {})})
        print('EVALUATED', key, summary[key]['accuracy'], flush=True)
    if parameter_fingerprint(model) != before or sha256(checkpoint) != run['selected_sha256']:
        raise ValueError('评价期间模型权重发生变化')
    write_csv(output / 'predictions.csv', records)
    write_json(output / 'result.json', {'run': run, 'metrics': summary, 'parameter_updates': 0,
        'checkpoint_sha256': run['selected_sha256'], 'manifest_sha256': run['manifest_sha256'],
        'elapsed_seconds': time.monotonic() - started})


if __name__ == '__main__':
    main()
