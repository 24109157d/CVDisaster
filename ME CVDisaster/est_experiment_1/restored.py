import tensorflow as tf

from common import sha256


class Position(tf.keras.layers.Layer):
    def build(self, shape):
        self.position = self.add_weight('position', shape=(1, shape[1], shape[2], shape[3]),
            initializer=tf.keras.initializers.RandomNormal(stddev=.02))

    def call(self, inputs):
        return inputs + self.position


class SatelliteModulation(tf.keras.layers.Layer):
    def __init__(self, dimension=256, strength=.1, **kwargs):
        super().__init__(**kwargs)
        self.strength = strength
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.satellite_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.reader = tf.keras.layers.MultiHeadAttention(2, 64, output_shape=dimension)
        self.hidden = tf.keras.layers.Dense(dimension, activation='gelu')
        self.film = tf.keras.layers.Dense(2 * dimension, kernel_initializer='zeros', bias_initializer='zeros')

    def call(self, inputs, training=None):
        ground, satellite = inputs
        normalized = self.norm(ground)
        context = self.reader(normalized, self.satellite_norm(satellite), training=training)
        gamma, beta = tf.split(tf.tanh(self.film(self.hidden(context))), 2, axis=-1)
        return ground + self.strength * (gamma * normalized + beta)


def classifier(name):
    return tf.keras.Sequential([tf.keras.layers.Dense(64), tf.keras.layers.LeakyReLU(),
        tf.keras.layers.Dropout(.2), tf.keras.layers.Dense(3, activation='softmax')], name=name)


def spatial_encoder(settings, modality):
    if sha256(settings['convnext_weights']) != settings['convnext_sha256']:
        raise ValueError('ConvNeXt 权重指纹不一致')
    return tf.keras.applications.ConvNeXtTiny(include_top=False, include_preprocessing=True,
        pooling=None, input_shape=tuple(settings[f'{modality}_shape']), weights=settings['convnext_weights'])


def token_head(ground, satellites, dual_scale=True, modulation=True, dimension=256, fusion_reader='joint'):
    if fusion_reader not in ('joint', 'global', 'none'):
        raise ValueError('卫星读取方式无效')
    target = Position(name='ground_position')(tf.keras.layers.Dense(dimension, name='ground_projection')(ground))
    target = tf.keras.layers.Reshape((-1, dimension))(target)
    projection = tf.keras.layers.Dense(dimension, name='satellite_projection')
    parts = []
    for index, feature in enumerate(satellites[:2 if dual_scale else 1]):
        feature = tf.keras.layers.AveragePooling2D(2)(projection(feature))
        feature = Position(name=f'satellite_position_{index}')(feature)
        parts.append(tf.keras.layers.Reshape((-1, dimension))(feature))
    satellite = tf.keras.layers.Concatenate(axis=1)(parts) if len(parts) > 1 else parts[0]
    if modulation and fusion_reader != 'none':
        source = parts[0] if fusion_reader == 'global' else satellite
        target = SatelliteModulation(dimension, name='satellite_modulation')([target, source])
    ground_context = tf.keras.layers.LayerNormalization(epsilon=1e-5, name='ground_context_norm')(
        tf.keras.layers.GlobalAveragePooling1D()(target))
    satellite_context = tf.keras.layers.LayerNormalization(epsilon=1e-5, name='satellite_context_norm')(
        tf.keras.layers.GlobalAveragePooling1D()(satellite))
    joint = tf.keras.layers.Concatenate(name='joint_context')(
        [ground_context, satellite_context, ground_context * satellite_context])
    base = tf.keras.layers.Dense(dimension, activation='gelu', name='joint_projection')(joint)
    return {'final': tf.keras.layers.Activation('linear', name='final')(classifier('shared_classifier')(base)),
            'satellite_aux': tf.keras.layers.Activation('linear', name='satellite_aux')(
                classifier('satellite_classifier')(tf.keras.layers.GlobalAveragePooling1D()(satellite)))}


def build_model(settings, variant='full'):
    if variant in ('ground', 'satellite'):
        image = tf.keras.Input(settings[f'{variant}_shape'], name=variant)
        feature = spatial_encoder(settings, variant)(image)
        feature = Position(name=f'{variant}_position')(
            tf.keras.layers.Dense(256, name=f'{variant}_projection')(feature))
        context = tf.keras.layers.LayerNormalization(epsilon=1e-5, name=f'{variant}_context_norm')(
            tf.keras.layers.GlobalAveragePooling2D()(feature))
        # 保持联合分类器的输入维度，缺少的视角使用零特征。
        empty = tf.zeros_like(context)
        contexts = [context, empty, empty] if variant == 'ground' else [empty, context, empty]
        hidden = tf.keras.layers.Dense(256, activation='gelu', name='joint_projection')(
            tf.keras.layers.Concatenate(name='joint_context')(contexts))
        probability = tf.keras.layers.Activation('linear', name='final')(classifier('shared_classifier')(hidden))
        return tf.keras.Model({variant: image}, {'final': probability}, name=f'est_4490600_{variant}')
    if variant != 'full':
        raise ValueError('模型视角无效')
    ground = tf.keras.Input(settings['ground_shape'], name='ground')
    satellite = tf.keras.Input(settings['satellite_shape'], name='satellite')
    ground_features = spatial_encoder(settings, 'ground')(ground)
    satellite_encoder = spatial_encoder(settings, 'satellite')
    satellite_encoder._name = 'satellite_encoder'
    local = tf.keras.layers.CenterCrop(settings['satellite_shape'][0] // 2,
                                      settings['satellite_shape'][1] // 2)(satellite)
    local = tf.keras.layers.Resizing(*settings['satellite_shape'][:2])(local)
    reader = settings.get('fusion_reader', 'joint')
    outputs = token_head(ground_features, [satellite_encoder(satellite), satellite_encoder(local)],
                         fusion_reader=reader)
    return tf.keras.Model({'ground': ground, 'satellite': satellite}, outputs, name=f'est_4490600_{reader}')


class BaseLoss(tf.keras.losses.Loss):
    def call(self, labels, probability):
        labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
        ce = tf.keras.losses.sparse_categorical_crossentropy(labels, probability)
        cumulative = tf.cumsum(probability, axis=-1)[:, :2]
        expected = tf.cast(labels[:, None] <= tf.range(2)[None, :], probability.dtype)
        ordinal = .5 * tf.reduce_sum(tf.square(cumulative - expected), axis=-1)
        return 1.3 * ce + .2 * ordinal
