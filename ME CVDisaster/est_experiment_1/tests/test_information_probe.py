import numpy as np
import tensorflow as tf

from common import ROOT, read_json
from information_probe import head, transform_satellite


def test_satellite_masks_on_real_image():
    case = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    path = ROOT / case['data_root'] / case['targets'][0]['satellite']
    image = tf.cast(tf.io.decode_png(tf.io.read_file(str(path)), channels=3), tf.float32)
    full = transform_satellite(image, 'paired').numpy()
    center = transform_satellite(image, 'center').numpy()
    surroundings = transform_satellite(image, 'surroundings').numpy()
    np.testing.assert_array_equal(center[56:168, 56:168], full[56:168, 56:168])
    np.testing.assert_array_equal(surroundings[:56], full[:56])
    assert np.ptp(center[:56], axis=(0, 1)).max() == 0
    assert np.ptp(surroundings[56:168, 56:168], axis=(0, 1)).max() == 0
    gray = transform_satellite(image, 'grayscale').numpy()
    np.testing.assert_array_equal(gray[:, :, 0], gray[:, :, 1])
    low = transform_satellite(image, 'low_resolution').numpy()
    assert low.shape == full.shape
    assert np.isfinite(low).all()
    assert np.mean(np.abs(low - full)) > 0


def test_interaction_control_parameter_count():
    product = head('product', 626)
    control = head('additive_control', 626)
    assert product.count_params() == control.count_params()
    assert head('concat', 626).count_params() < product.count_params()
