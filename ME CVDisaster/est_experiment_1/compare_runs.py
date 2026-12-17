import argparse
from pathlib import Path

import pandas as pd

from analysis import load_predictions, paired_group_comparison
from common import new_directory, read_json, write_csv, write_json


def compare(reference, candidate, repetitions=10000):
    reports = [read_json(path / 'result.json') for path in (reference, candidate)]
    for report in reports:
        run = report['run']
        if (run['stage'] != 'author' or run['evaluation_protocol'] != 'author_holdout'
                or run['completed_epochs'] != 200 or run['stop_epoch'] != 200
                or run['train_count'] != 2472 or run['held_count'] != 1649):
            raise ValueError('比较需要完整的作者评价流程')
    before, after = [report['run'] for report in reports]
    keys = ('split_seed', 'train_ratio', 'epochs', 'batch_size', 'ground_shape', 'satellite_shape',
            'learning_rate', 'warmup_learning_rate', 'warmup_steps')
    if (before['manifest_sha256'] != after['manifest_sha256']
            or any(before['settings'][key] != after['settings'][key] for key in keys)):
        raise ValueError('比较的数据或训练预算不一致')
    frames = [pd.read_csv(path / 'predictions.csv', dtype={'sample_id': str}) for path in (reference, candidate)]
    frames = [frame[(frame['condition'] == 'paired') & (frame['condition_seed'] == 42)] for frame in frames]
    classes, joined = compare_cases(*frames)
    statistics = paired_group_comparison(
        load_predictions([candidate / 'predictions.csv'], 'paired', 'all'),
        load_predictions([reference / 'predictions.csv'], 'paired', 'all'), 'sequence', repetitions)
    return {'reference': str(reference), 'candidate': str(candidate),
            'reference_metrics': reports[0]['metrics']['paired_42'],
            'candidate_metrics': reports[1]['metrics']['paired_42'],
            'classes': classes, 'statistics': statistics,
            'interpretation': '同一留出部分选择 epoch 并报告；区间未计入模型选择与多次方案选择的不确定性。'}, joined


def compare_cases(reference, candidate):
    joined = reference.merge(candidate, on='sample_id', suffixes=('_reference', '_candidate'),
                            how='outer', validate='one_to_one', indicator=True)
    if (len(joined) != 1649 or not (joined['_merge'] == 'both').all()
            or not (joined['label_reference'] == joined['label_candidate']).all()):
        raise ValueError('逐目标比较的数据不一致')
    correct_before = joined['prediction_reference'] == joined['label_reference']
    correct_after = joined['prediction_candidate'] == joined['label_candidate']
    joined['change'] = 'unchanged'
    joined.loc[~correct_before & correct_after, 'change'] = 'corrected'
    joined.loc[correct_before & ~correct_after, 'change'] = 'harmed'
    classes = {}
    for label, name in enumerate(('Minor', 'Moderate', 'Severe')):
        subset = joined['label_reference'] == label
        classes[name] = {'count': int(subset.sum()),
            'corrected': int((subset & ~correct_before & correct_after).sum()),
            'harmed': int((subset & correct_before & ~correct_after).sum()),
            'reference_recall': float(correct_before[subset].mean()),
            'candidate_recall': float(correct_after[subset].mean())}
    return classes, joined


def main():
    parser = argparse.ArgumentParser(description='相同作者流程下的 EST 逐目标比较')
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report, cases = compare(args.reference, args.candidate)
    output = new_directory(args.output)
    write_json(output / 'comparison.json', report)
    write_csv(output / 'cases.csv', cases.to_dict('records'))


if __name__ == '__main__':
    main()
