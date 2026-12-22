from pathlib import Path
import sys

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
    if set(changes) != {'experiment', 'top_crop', 'zoom', 'center_size'}:
        raise ValueError('实验二配置字段不符')
    if changes['top_crop'] != 64 or changes['zoom'] != 1.125:
        raise ValueError('全景采样要求保留底部 448 行并等比例放大 9/8')
    size = changes['center_size']
    if type(size) is not int or not 0 < size < 512 or size % 2:
        raise ValueError('中心窗口边长应为小于 512 的正偶数')
    return {**base, **changes}


class PanoramaZoom(tf.keras.layers.Layer):
    def __init__(self, config, **kwargs):
        super().__init__(**kwargs)
        self.top = config['top_crop']
        self.scale = config['zoom']

    def call(self, image):
        strip = image[:, self.top:, :, :]
        # 左右各接入对侧 32 列，放大后各为 36 列。保留 32 列供卷积跨接缝读取。
        wrapped = tf.concat([strip[:, :, -32:], strip, strip[:, :, :32]], axis=2)
        height, width = wrapped.shape[1:3]
        zoomed = tf.image.resize(wrapped, [int(height * self.scale), int(width * self.scale)],
                                 method='bilinear')
        return tf.pad(zoomed[:, :, 4:-4, :], [[0, 0], [4, 4], [0, 0], [0, 0]], mode='SYMMETRIC')


class RowPooling(tf.keras.layers.Layer):
    def build(self, shape):
        if tuple(shape[1:]) != (576, 256):
            raise ValueError('街景特征应包含 16×36 个位置')
        self.logits = self.add_weight('row_logits', shape=(16,), initializer='zeros')

    def call(self, tokens):
        rows = tf.reduce_mean(tf.reshape(tokens, (-1, 16, 36, 256)), axis=2)
        return tf.reduce_sum(rows * tf.nn.softmax(self.logits)[None, :, None], axis=1)


def build_model(config):
    layers = tf.keras.layers
    ground = tf.keras.Input(config['ground_shape'], name='ground')
    satellite = tf.keras.Input(config['satellite_shape'], name='satellite')
    sampled = PanoramaZoom(config, name='panorama_zoom')(ground)
    encoder_config = dict(config, ground_shape=list(sampled.shape[1:]))
    g = spatial_encoder(encoder_config, 'ground')(sampled)
    # 两端各移除一列重复的特征，池化范围正好覆盖一圈。
    g = layers.Cropping2D(((0, 0), (1, 1)), name='one_circle')(g)
    g = Position(name='ground_position')(layers.Dense(256, name='ground_projection')(g))
    g = layers.Reshape((576, 256))(g)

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
    return tf.keras.Model({'ground': ground, 'satellite': satellite}, outputs, name='est_panorama')
