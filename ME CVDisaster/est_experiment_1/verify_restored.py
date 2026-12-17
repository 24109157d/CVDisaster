from pathlib import Path

import numpy as np
import tensorflow as tf

from common import ROOT, configuration, read_json
from dataset import make_dataset
from models import build_model, compile_model


def main():
    settings = configuration()
    settings['convnext_weights'] = str(ROOT / '.local-cache/pretrained/convnext_tiny_notop.h5')
    settings['ground_shape'], settings['satellite_shape'] = [224, 448, 3], [224, 224, 3]
    case = read_json(ROOT / '.local-cache/model-validation-data/cases-local-20261124.json')
    settings['data_root'] = case['data_root']
    images, labels = next(iter(make_dataset(case['targets'], settings, 'full')))
    model = build_model(settings)
    assert set(model.input_names) == {'ground', 'satellite'}
    outputs = model(images, training=False)
    for value in outputs.values():
        assert value.shape == (3, 3)
        np.testing.assert_allclose(tf.reduce_sum(value, axis=1), 1., atol=1e-6)
    # 真实图像上的梯度检查覆盖两个编码器及调制输出层。
    with tf.GradientTape() as tape:
        values = model(images, training=False)
        loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, values['final']))
    gradients = tape.gradient(loss, model.trainable_variables)
    for name in ('satellite_modulation', 'convnext_tiny', 'satellite_encoder'):
        identifiers = {id(v) for v in model.get_layer(name).trainable_variables}
        selected = [g for v, g in zip(model.trainable_variables, gradients) if id(v) in identifiers and g is not None]
        assert selected and any(float(tf.reduce_sum(tf.abs(g))) > 0 for g in selected)
    print('真实图像双输入、概率与梯度检查通过', flush=True)


if __name__ == '__main__':
    main()
