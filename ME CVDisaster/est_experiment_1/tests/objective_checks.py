import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score, recall_score

from common import ROOT, configuration
from models import ClassificationLoss, ModerateMetric
from training import moderate_eligibility, moderate_protection


def archived_predictions():
    directory = ROOT / '.local-cache/result-4490600'
    frames = []
    for variant in ('no_satellite', 'full'):
        frame = pd.read_csv(directory / variant / 'predictions.csv', dtype={'sample_id': str})
        frames.append(frame[frame['condition'] == 'paired'].set_index('sample_id').sort_index())
    pd.testing.assert_series_equal(frames[0]['label'], frames[1]['label'])
    return frames


def test_real_moderate_protection_and_reference_gradient():
    reference, final = archived_predictions()
    labels = reference['label'].to_numpy(np.int32)
    before = tf.Variable(reference[['p0', 'p1', 'p2']].to_numpy(np.float32))
    after = tf.Variable(final[['p0', 'p1', 'p2']].to_numpy(np.float32))
    settings = configuration()
    with tf.GradientTape() as tape:
        loss = moderate_protection(labels, before, after, settings['protection_tolerance'])
        total = tf.reduce_sum(loss)
    correct = (labels == 1) & (before.numpy().argmax(axis=1) == 1)
    expected = correct * np.maximum(before.numpy()[:, 1] - after.numpy()[:, 1]
                                     - settings['protection_tolerance'], 0)
    np.testing.assert_allclose(loss, expected, atol=1e-7)
    assert np.count_nonzero(expected) > 0
    reference_gradient, final_gradient = tape.gradient(total, [before, after])
    assert reference_gradient is None
    assert bool(tf.reduce_all(tf.math.is_finite(final_gradient)))
    assert float(tf.norm(final_gradient)) > 0


def test_real_moderate_metrics_and_selection_constraint():
    reference, final = archived_predictions()
    labels = reference['label'].to_numpy(np.int32)
    logs = {}
    for name, frame in (('base', reference), ('final', final)):
        probability = frame[['p0', 'p1', 'p2']].to_numpy(np.float32)
        predicted = probability.argmax(axis=1)
        for score, scorer in (('recall', recall_score), ('f1', f1_score)):
            metric = ModerateMetric(score)
            for start in range(0, len(labels), 12):
                metric.update_state(labels[start:start + 12], probability[start:start + 12])
            expected = scorer(labels, predicted, labels=[1], average=None, zero_division=0)[0]
            np.testing.assert_allclose(metric.result(), expected, atol=1e-7)
            logs[f'val_{name}_moderate_{score}'] = float(metric.result())
            metric.reset_state()
            assert float(metric.result()) == 0
    eligible, diagnostic = moderate_eligibility(logs)
    assert not eligible
    assert diagnostic == logs


def test_real_weighted_classification_loss():
    _, final = archived_predictions()
    labels = final['label'].to_numpy(np.int32)
    probability = final[['p0', 'p1', 'p2']].to_numpy(np.float32)
    settings = configuration()
    loss = ClassificationLoss(settings['lambda_ordinal'], settings['ordinal_boundary_weights'],
                              settings['class_weights'])
    cumulative = probability.cumsum(axis=1)[:, :2]
    ordinal = .5 * ((cumulative - (labels[:, None] <= np.arange(2))) ** 2).sum(axis=1)
    expected = np.asarray(settings['class_weights'])[labels] * (
        -np.log(np.clip(probability[np.arange(len(labels)), labels], 1e-7, 1))
        + settings['lambda_ordinal'] * ordinal)
    np.testing.assert_allclose(loss(labels, probability), expected.mean(), rtol=1e-5)
