import pandas as pd

from common import ROOT
from compare_runs import compare_cases


def test_historical_real_predictions():
    frame = pd.read_csv(ROOT / '.local-cache/result-4490600/full/predictions.csv', dtype={'sample_id': str})
    frame = frame[(frame['condition'] == 'paired') & (frame['condition_seed'] == 42)]
    base = frame[['sample_id', 'label', 'base_prediction']].rename(columns={'base_prediction': 'prediction'})
    final = frame[['sample_id', 'label', 'prediction']]
    classes, cases = compare_cases(base, final)
    assert len(cases) == 1649
    assert sum(value['corrected'] for value in classes.values()) == 2
    assert sum(value['harmed'] for value in classes.values()) == 4
    assert classes['Moderate']['count'] == 596
    assert classes['Moderate']['reference_recall'] == 332 / 596
    assert classes['Moderate']['candidate_recall'] == 331 / 596
