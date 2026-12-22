from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'est_experiment_1'
sys.path.insert(0, str(BASE))
from common import configuration, read_json
from restored import Position, SatelliteModulation, classifier, spatial_encoder


def settings():
    base = configuration(BASE / 'config.json')
    if base != read_json(BASE / 'results/4775656/training.json')['settings']:
        raise ValueError('基础配置与 4775656 不一致')
    changes = read_json(ROOT / 'config.json')
    if set(changes) != {'experiment', 'source_edges', 'output_edges', 'center_size'}:
        raise ValueError('实验二配置字段不符')
    size = changes['center_size']
    if type(size) is not int or not 0 < size < 512 or size % 2:
        raise ValueError('中心窗口边长应为小于 512 的正偶数')
    return {**base, **changes}


def row_positions(config):
    source = np.asarray(config['source_edges'], dtype=np.float64)
    output = np.asarray(config['output_edges'], dtype=np.float64)
    if (source.shape != (5,) or output.shape != (5,) or source[0] < 0 or source[-1] != 512
            or output[0] != 0 or output[-1] != 512 or np.any(np.diff(source) <= 0)
            or np.any(np.diff(output) <= 0) or not np.all(source == np.floor(source))):
        raise ValueError('垂直采样边界无效')
    # 按像素中心反查源图行坐标。限制上界和下界，保留底部，排除已裁去的顶部。
    source[[0, -1]] += [.5, -.5]
    output[[0, -1]] += [.5, -.5]
    positions = PchipInterpolator(output, source)(np.arange(512) + .5) - .5
    return positions.astype(np.float32)


class VerticalSampling(tf.keras.layers.Layer):
    def __init__(self, config, **kwargs):
        super().__init__(**kwargs)
        positions = row_positions(config)
        lower = positions.astype(np.int32)
        self.lower = tf.constant(lower)
        self.upper = tf.constant(np.minimum(lower + 1, 511))
        self.fraction = tf.constant((positions - lower).astype(np.float32)[None, :, None, None])

    def call(self, image):
        first = tf.gather(image, self.lower, axis=1)
        second = tf.gather(image, self.upper, axis=1)
        return first + self.fraction * (second - first)


class RowPooling(tf.keras.layers.Layer):
    def build(self, shape):
        if tuple(shape[1:]) != (512, 256):
            raise ValueError('街景特征应包含 16×32 个位置')
        self.logits = self.add_weight('row_logits', shape=(16,), initializer='zeros')

    def call(self, tokens):
        rows = tf.reduce_mean(tf.reshape(tokens, (-1, 16, 32, 256)), axis=2)
        return tf.reduce_sum(rows * tf.nn.softmax(self.logits)[None, :, None], axis=1)


def build_model(config):
    layers = tf.keras.layers
    ground = tf.keras.Input(config['ground_shape'], name='ground')
    satellite = tf.keras.Input(config['satellite_shape'], name='satellite')
    sampled = VerticalSampling(config, name='vertical_sampling')(ground)
    g = spatial_encoder(config, 'ground')(sampled)
    g = Position(name='ground_position')(layers.Dense(256, name='ground_projection')(g))
    g = layers.Reshape((512, 256))(g)

    encoder = spatial_encoder(config, 'satellite')
    encoder._name = 'satellite_encoder'
    size = config['center_size']
    center = layers.CenterCrop(size, size, name='satellite_center')(satellite)
    center = layers.Resizing(512, 512, interpolation='bilinear')(center)
    projection = layers.Dense(256, name='satellite_projection')
    parts = []
    for index, image in enumerate((satellite, center)):
        feature = layers.AveragePooling2D(2)(projection(encoder(image)))
        feature = Position(name=f'satellite_position_{index}')(feature)
        parts.append(layers.Reshape((64, 256))(feature))

    # 保留 global 组的卫星读取方式和双尺度分类路径。
    target = SatelliteModulation(name='satellite_modulation')([g, parts[0]])
    pooled = RowPooling(name='row_pooling')(target)
    street = layers.LayerNormalization(epsilon=1e-5, name='ground_context_norm')(pooled)
    complete = layers.GlobalAveragePooling1D()(layers.Concatenate(axis=1)(parts))
    overhead = layers.LayerNormalization(epsilon=1e-5, name='satellite_context_norm')(complete)
    joint = layers.Concatenate(name='joint_context')([street, overhead, street * overhead])
    hidden = layers.Dense(256, activation='gelu', name='joint_projection')(joint)
    outputs = {
        'final': layers.Activation('linear', name='final')(classifier('shared_classifier')(hidden)),
        'satellite_aux': layers.Activation('linear', name='satellite_aux')(
            classifier('satellite_classifier')(complete))}
    return tf.keras.Model({'ground': ground, 'satellite': satellite}, outputs, name='est_vertical')
