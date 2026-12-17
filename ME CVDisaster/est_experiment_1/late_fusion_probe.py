import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def fit(values, labels, groups):
    scores = []
    choices = (.01, .1, 1., 10.)
    folds = list(GroupKFold(3).split(values, labels, groups))
    for strength in choices:
        prediction = np.empty(len(labels), dtype=int)
        for train, held in folds:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=3000))
            model.fit(values[train], labels[train])
            prediction[held] = model.predict(values[held])
        scores.append(float(np.mean(prediction == labels)))
    selected = choices[int(np.argmax(scores))]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=selected, max_iter=3000))
    model.fit(values, labels)
    return model, selected


def metrics(probability, labels):
    if probability.shape != (len(labels), 3) or not np.isfinite(probability).all():
        raise ValueError('预测概率无效')
    np.testing.assert_allclose(probability.sum(axis=1), 1., atol=1e-6)
    prediction = probability.argmax(axis=1)
    return {'accuracy': float(np.mean(prediction == labels)),
            'macro_f1': float(f1_score(labels, prediction, average='macro')),
            'predictions': prediction.tolist()}


def difference(left, right, labels, groups, seed):
    delta = (left == labels).astype(float) - (right == labels)
    indices = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(seed)
    samples = [delta[np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))])].mean()
               for _ in range(2000)]
    return {'accuracy_difference': float(delta.mean()), 'sequence_ci95': np.quantile(samples, [.025, .975]).tolist(),
            'corrected': int(np.sum((left == labels) & (right != labels))),
            'corrupted': int(np.sum((left != labels) & (right == labels)))}


def main():
    parser = argparse.ArgumentParser(description='固定特征的概率融合 CPU 检查')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURMD_NODENAME'):
        raise RuntimeError('实验需要 Slurm 计算节点')
    warnings.filterwarnings('error', category=ConvergenceWarning)
    metadata = json.loads((args.features / 'result.json').read_text())
    manifest_bytes = (args.manifest / 'manifest.json').read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != metadata['manifest_sha256']:
        raise ValueError('缓存特征的数据名单不一致')
    manifest = json.loads(manifest_bytes)
    rows = {}
    for split in ('train', 'validation'):
        path = args.manifest / f'{split}.csv'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['files'][path.name]:
            raise ValueError('数据名单文件指纹不一致')
        rows[split] = read_rows(path)
    y, target = [np.array([int(row['label']) for row in rows[name]]) for name in rows]
    groups, validation_groups = [np.array([row['sequence'] for row in rows[name]]) for name in rows]
    if set(groups) & set(validation_groups):
        raise ValueError('训练和验证 Sequence 重合')
    features = {(split, modality): np.load(args.features / f'{split}_{modality}.npy', allow_pickle=False)
                for split in rows for modality in ('ground', 'satellite')}
    for (split, modality), values in features.items():
        if values.shape != (len(rows[split]), 768) or not np.isfinite(values).all():
            raise ValueError(f'缓存特征无效: {split} {modality}')
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'manifest_sha256': metadata['manifest_sha256'], 'runs': {},
              'interpretation': '冻结编码特征；概率权重和正则强度仅在训练部分选择；属于探索性比较'}
    for seed in (626, 627, 628):
        fitting, held = next(GroupShuffleSplit(1, test_size=.2, random_state=seed).split(y, y, groups))
        inner, outer, current = {}, {}, {}
        for modality in ('ground', 'satellite'):
            values = features[('train', modality)]
            model, strength = fit(values[fitting], y[fitting], groups[fitting])
            inner[modality] = model.predict_proba(values[held])
            model = make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=3000))
            model.fit(values, y)
            outer[modality] = model.predict_proba(features[('validation', modality)])
            current[modality] = {**metrics(outer[modality], target), 'selected_c': strength}
        weights = np.linspace(0., 1., 11)
        scores = [float(np.mean(((1 - weight) * inner['ground'] + weight * inner['satellite']).argmax(axis=1)
                               == y[held])) for weight in weights]
        weight = float(weights[int(np.argmax(scores))])
        probability = (1 - weight) * outer['ground'] + weight * outer['satellite']
        current['late_fusion'] = {**metrics(probability, target), 'satellite_weight': weight,
                                  'selection_accuracy': scores}
        current['late_vs_ground'] = difference(probability.argmax(axis=1), outer['ground'].argmax(axis=1),
                                                target, validation_groups, seed)
        current['wrong_satellite_accuracy'] = []
        for shuffle_seed in range(42, 47):
            rng = np.random.default_rng(shuffle_seed)
            order = rng.permutation(len(target))
            replaced = np.empty(len(target), dtype=int)
            replaced[order] = np.roll(order, 1)
            wrong = (1 - weight) * outer['ground'] + weight * outer['satellite'][replaced]
            current['wrong_satellite_accuracy'].append(metrics(wrong, target)['accuracy'])
        result['runs'][str(seed)] = current
        print('LATE_FUSION', seed, weight, current['ground']['accuracy'],
              current['late_fusion']['accuracy'], flush=True)
        with (args.output / f'seed-{seed}.json').open('x', encoding='utf-8') as stream:
            json.dump(current, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with (args.output / 'result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
