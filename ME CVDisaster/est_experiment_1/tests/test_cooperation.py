import numpy as np
import tensorflow as tf

from common import ROOT, configuration, image_path, read_json
from cooperation_probe import CASES, build
from restored import spatial_encoder, BaseLoss


def test_matched_initialization_and_real_training():
    settings = configuration()
    settings['convnext_weights'] = str(ROOT / '.local-cache/pretrained/convnext_tiny_notop.h5')
    settings['ground_shape'] = settings['satellite_shape'] = [224, 224, 3]
    data = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    settings['data_root'] = data['data_root']
    encoder = spatial_encoder(settings, 'satellite')
    features = {}
    for modality in ('ground', 'satellite'):
        images = tf.stack([tf.image.resize(tf.io.decode_png(tf.io.read_file(
            image_path(settings['data_root'], row[modality])), channels=3), (224, 224)) for row in data['targets']])
        features[modality] = encoder(images, training=False).numpy()
        if modality == 'satellite':
            local = tf.image.resize(tf.image.central_crop(images, .5), (224, 224))
            features['local'] = encoder(local, training=False).numpy()
    labels = np.array([int(row['label']) for row in data['targets']])
    shapes = {name: value.shape[1:] for name, value in features.items()}
    reference, _ = build(shapes, 'joint', 626)
    initial = {layer.name: layer.get_weights() for layer in reference.layers if layer.weights}
    expected = reference(features, training=False)['final'].numpy()
    for case in CASES:
        model, _ = build(shapes, case, 626)
        for layer in model.layers:
            if layer.weights:
                layer.set_weights(initial[layer.name])
        np.testing.assert_allclose(model(features, training=False)['final'], expected, atol=1e-6)
        model.compile(tf.keras.optimizers.Adam(.001),
            loss={'final': BaseLoss(), 'satellite_aux': tf.keras.losses.SparseCategoricalCrossentropy()},
            loss_weights={'final': 1., 'satellite_aux': .1})
        loss = model.train_on_batch(features, {'final': labels, 'satellite_aux': labels})
        assert np.isfinite(loss).all()
        assert any(np.any(value != 0) for value in model.get_layer('satellite_modulation').film.get_weights())
