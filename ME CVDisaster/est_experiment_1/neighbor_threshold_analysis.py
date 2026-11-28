import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod

from common import ROOT, load_manifest, new_directory, sha256, write_csv, write_json
from prepare import neighbors


RADII = (50, 75, 100, 150, 200, 300, 500, None)
TIMES = (60, 120, 300, 600, None)


def fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def candidates_by_target(frame):
    geod = Geod(ellps='WGS84')
    candidates = []
    for _, sequence in frame.groupby('sequence', sort=False):
        target, neighbor = np.meshgrid(sequence.index.to_numpy(), sequence.index.to_numpy(), indexing='ij')
        valid = target != neighbor
        target, neighbor = target[valid], neighbor[valid]
        first, second = frame.loc[target], frame.loc[neighbor]
        _, _, distance = geod.inv(first['longitude'].to_numpy(), first['latitude'].to_numpy(),
                                 second['longitude'].to_numpy(), second['latitude'].to_numpy())
        candidates.append(pd.DataFrame({
            'target_index': target, 'neighbor_index': neighbor,
            'sample_id': first['sample_id'].to_numpy(), 'neighbor_id': second['sample_id'].to_numpy(),
            'distance_m': distance,
            'abs_time': np.abs(second['timestamp'].to_numpy() - first['timestamp'].to_numpy())}))
    return pd.concat(candidates, ignore_index=True).sort_values(
        ['target_index', 'distance_m', 'abs_time', 'neighbor_id'])


def select(candidates, radius, seconds):
    allowed = candidates[(candidates['distance_m'] <= (math.inf if radius is None else radius))
                         & (candidates['abs_time'] <= (math.inf if seconds is None else seconds))]
    return allowed.groupby('target_index', sort=False).head(2), len(allowed)


def edge_keys(selection):
    return set(zip(selection['sample_id'], selection['neighbor_id']))


def summarize(split, frame, selection, counts, baseline, radius, seconds):
    labels = frame['label'].to_numpy()
    target_indices = selection['target_index'].to_numpy(dtype=int)
    neighbor_indices = selection['neighbor_index'].to_numpy(dtype=int)
    sizes = np.bincount(target_indices, minlength=len(frame))
    edges = edge_keys(selection)
    original = edge_keys(baseline)
    new_edges = edges - original
    original_targets = set(baseline['sample_id'])
    new_targets = set(selection['sample_id']) - original_targets
    same = labels[target_indices] == labels[neighbor_indices]

    def agreement(mask):
        return float(same[mask].mean()) if np.count_nonzero(mask) else None

    selected_distance = selection['distance_m'].to_numpy()
    selected_time = selection['abs_time'].to_numpy()
    new_edge_mask = np.array([(first, second) in new_edges
                             for first, second in zip(selection['sample_id'], selection['neighbor_id'])])
    first_mask = ~selection['sample_id'].duplicated().to_numpy()
    common_mask = selection['sample_id'].isin(original_targets).to_numpy()
    new_target_mask = selection['sample_id'].isin(new_targets).to_numpy()
    result = {
        'split': split, 'radius_m': radius, 'time_seconds': seconds, 'targets': len(frame),
        'zero_neighbors': int((sizes == 0).sum()), 'one_neighbor': int((sizes == 1).sum()),
        'two_neighbors': int((sizes == 2).sum()), 'coverage': float((sizes > 0).mean()),
        'selected_edges': len(edges), 'neighbors_per_target': float(sizes.mean()),
        'eligible_candidates_per_target': float(counts / len(frame)),
        'same_label_edges': int(same.sum()),
        'same_label_rate': fraction(same.sum(), len(same)), 'first_neighbor_same_label_rate': agreement(first_mask),
        'newly_covered_targets': len(new_targets), 'new_selected_edges': len(new_edges),
        'new_edges_same_label_rate': agreement(new_edge_mask),
        'new_targets_same_label_rate': agreement(new_target_mask),
        'baseline_covered_targets_same_label_rate': agreement(common_mask),
        'replaced_baseline_edges': len(original - edges),
        'median_distance_m': float(np.median(selected_distance)) if len(selected_distance) else None,
        'median_time_seconds': float(np.median(selected_time)) if len(selected_time) else None,
        'p95_distance_m': float(np.quantile(selected_distance, .95)) if len(selected_distance) else None,
        'p95_time_seconds': float(np.quantile(selected_time, .95)) if len(selected_time) else None}
    for label in range(3):
        chosen = labels[target_indices] == label
        result[f'class_{label}_coverage'] = float((sizes[labels == label] > 0).mean())
        result[f'class_{label}_same_label_rate'] = agreement(chosen)
    return result


def main():
    parser = argparse.ArgumentParser(description='固定 EST 划分下的邻图阈值统计')
    parser.add_argument('--manifest', type=Path, default=ROOT / '.local-cache/manifest-est626')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if manifest['neighbor_settings'] != {'neighbors': 2, 'radius_m': 50.0,
                                        'time_seconds': 60.0, 'past_only': False}:
        raise ValueError('统计要求明确的 50 米、60 秒、最多两张基准')
    initial_digest = sha256(args.manifest / 'manifest.json')
    configuration_digest = sha256(ROOT / 'config.json')
    results = []
    for split in ('train', 'validation', 'refit', 'test'):
        frame = pd.read_csv(args.manifest / f'{split}.csv', dtype={'sample_id': str, 'sequence': str})
        if frame['sample_id'].duplicated().any():
            raise ValueError('固定清单包含重复目标')
        candidates = candidates_by_target(frame)
        baseline, _ = select(candidates, 50, 60)
        expected = neighbors(frame, manifest['neighbor_settings'])
        archived = pd.read_csv(args.manifest / f'{split}_neighbors.csv', dtype={'sample_id': str, 'neighbor_id': str})
        expected_keys = {(item['sample_id'], item['neighbor_id'], item['rank']) for item in expected}
        baseline = baseline.copy()
        baseline['rank'] = baseline.groupby('sample_id', sort=False).cumcount()
        selected_keys = {(row.sample_id, row.neighbor_id, row.rank) for row in baseline.itertuples(index=False)}
        archived_keys = {(row.sample_id, row.neighbor_id, row.rank) for row in archived.itertuples(index=False)}
        if selected_keys != expected_keys or selected_keys != archived_keys:
            raise ValueError('基准邻图与现有代码及固定索引不一致')
        for radius, seconds in ((100, 120), (None, None)):
            selected, _ = select(candidates, radius, seconds)
            observed_keys = {(row.sample_id, row.neighbor_id, rank)
                             for _, values in selected.groupby('sample_id', sort=False)
                             for rank, row in enumerate(values.itertuples(index=False))}
            direct = neighbors(frame, {'neighbors': 2, 'past_only': False,
                                      'radius_m': math.inf if radius is None else radius,
                                      'time_seconds': math.inf if seconds is None else seconds})
            direct_keys = {(item['sample_id'], item['neighbor_id'], item['rank']) for item in direct}
            if observed_keys != direct_keys:
                raise ValueError('放宽后的邻图与现有选择函数不一致')
        by_limit = {}
        for radius in RADII:
            for seconds in TIMES:
                selection, counts = select(candidates, radius, seconds)
                result = summarize(split, frame, selection, counts, baseline, radius, seconds)
                results.append(result)
                by_limit[radius, seconds] = result
        for radius_index, radius in enumerate(RADII):
            for time_index, seconds in enumerate(TIMES):
                current = by_limit[radius, seconds]
                for earlier in (by_limit[RADII[max(0, radius_index - 1)], seconds],
                                by_limit[radius, TIMES[max(0, time_index - 1)]]):
                    if (current['coverage'] < earlier['coverage']
                            or current['selected_edges'] < earlier['selected_edges']):
                        raise ValueError('放宽限制后邻图数量未保持单调性')
        unlimited = by_limit[None, None]
        sequence_sizes = frame.groupby('sequence')['sample_id'].transform('size')
        if (unlimited['zero_neighbors'] != int((sequence_sizes == 1).sum())
                or unlimited['selected_edges'] != int(np.minimum(sequence_sizes - 1, 2).sum())):
            raise ValueError('无限制统计与 Sequence 数量不一致')
        print('ANALYZED', split, len(frame), flush=True)
    if sha256(args.manifest / 'manifest.json') != initial_digest or sha256(ROOT / 'config.json') != configuration_digest:
        raise ValueError('统计期间固定清单或训练配置发生变化')
    load_manifest(args.manifest)
    output = new_directory(args.output)
    write_csv(output / 'summary.csv', results)
    write_json(output / 'summary.json', {
        'manifest_sha256': initial_digest, 'configuration_sha256': configuration_digest,
        'source_sha256': sha256(Path(__file__)), 'radii_m': RADII, 'times_seconds': TIMES,
        'selection': 'same_sequence_same_split_distance_then_time_then_id_top2',
        'image_content_deduplication': False, 'label_used_for_selection': False,
        'baseline_code_and_index_verified': True, 'monotonic_counts_verified': True,
        'relaxed_selection_verified_with_production_function': True,
        'unlimited_sequence_counts_verified': True, 'results': results})


if __name__ == '__main__':
    main()
