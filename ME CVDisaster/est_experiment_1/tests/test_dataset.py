import numpy as np
import pytest
import tensorflow as tf

from common import ROOT, configuration, read_json
from conditions import wrong_permutation
from dataset import make_dataset


@pytest.fixture(scope='module')
def real_case():
    case = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    settings = configuration()
    settings['data_root'] = case['data_root']
    return case['targets'], settings


def test_original_raw_pixels_and_label_order(real_case):
    rows, settings = real_case
    inputs, labels = next(iter(make_dataset(rows, settings, 'full')))
    np.testing.assert_array_equal(labels, [int(row['label']) for row in rows])
    for modality in ('ground', 'satellite'):
        expected = tf.image.resize(tf.io.decode_png(tf.io.read_file(
            str(ROOT / settings['data_root'] / rows[0][modality])), channels=3), settings[f'{modality}_shape'][:2])
        np.testing.assert_array_equal(inputs[modality][0], expected)
        assert float(tf.reduce_max(inputs[modality])) > 1
        assert inputs[modality].shape == (3, *settings[f'{modality}_shape'])


@pytest.mark.parametrize('condition', ['wrong', 'zero', 'noise', 'gaussian'])
def test_satellite_replacement_preserves_ground_and_labels(real_case, condition):
    rows, settings = real_case
    paired, labels = next(iter(make_dataset(rows, settings, 'full')))
    changed, changed_labels = next(iter(make_dataset(rows, settings, 'full', condition, 42)))
    np.testing.assert_array_equal(paired['ground'], changed['ground'])
    np.testing.assert_array_equal(labels, changed_labels)
    assert np.isfinite(changed['satellite']).all()
    assert changed['satellite'].shape == paired['satellite'].shape
    if condition == 'wrong':
        np.testing.assert_array_equal(changed['satellite'], paired['satellite'].numpy()[wrong_permutation(len(rows), 42)])
    elif condition == 'zero':
        assert np.count_nonzero(changed['satellite']) == 0
    else:
        assert np.any(changed['satellite'].numpy() != paired['satellite'].numpy())


@pytest.mark.parametrize('variant', ['ground', 'satellite'])
def test_independent_single_view_inputs(real_case, variant):
    rows, settings = real_case
    inputs, labels = next(iter(make_dataset(rows, settings, variant)))
    assert set(inputs) == {variant}
    np.testing.assert_array_equal(labels, [int(row['label']) for row in rows])
