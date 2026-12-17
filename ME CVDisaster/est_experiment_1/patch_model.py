import tensorflow as tf

from restored import Position, SatelliteModulation, classifier, spatial_encoder


def satellite_views(image, size):
    shape = tf.shape(image)
    tf.debugging.assert_greater_equal(shape[:2], [8, 8])
    height, width = shape[0] * 5 // 8, shape[1] * 5 // 8
    patches = []
    for top in (0, shape[0] - height):
        for left in (0, shape[1] - width):
            bottom, right = top + height, left + width
            patches.append(tf.image.resize(image[top:bottom, left:right], size))
    return tf.image.resize(image, size), tf.stack(patches)


class PatchGate(tf.keras.layers.Layer):
    def __init__(self, mode='gated', **kwargs):
        super().__init__(**kwargs)
        if mode not in ('gated', 'uniform'):
            raise ValueError('切片汇总方式无效')
        self.mode = mode
        self.query = tf.keras.layers.Dense(256)
        self.coordinates = tf.keras.layers.Dense(256)
        self.token_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.context_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.reader = tf.keras.layers.MultiHeadAttention(2, 64, output_shape=256)
        self.strength = tf.keras.layers.Dense(1, activation='sigmoid',
            bias_initializer=tf.keras.initializers.Constant(-2.))

    def call(self, inputs, training=None):
        ground, full, patches = inputs
        height, width = int(patches.shape[2]), int(patches.shape[3])
        # 同一原图位置具有相同的坐标，窗口编号不代替空间位置。
        grid = tf.stack(tf.meshgrid((tf.range(width, dtype=tf.float32) + .5) / width,
                                   (tf.range(height, dtype=tf.float32) + .5) / height), axis=-1)
        coordinates = tf.stack([grid * .625 + [x, y] for y in (0., .375) for x in (0., .375)])
        tokens = tf.reshape(patches + self.coordinates(coordinates), [-1, 4 * height * width, 256])
        tokens = self.token_norm(tokens)
        condition = tf.concat([ground, full], axis=-1)
        if self.mode == 'uniform':
            weights = tf.ones_like(tokens[:, :, 0]) / tf.cast(4 * height * width, tokens.dtype)
            context = tf.reduce_mean(tokens, axis=1)
        else:
            context, attention = self.reader(self.query(condition)[:, None, :], tokens,
                return_attention_scores=True, training=training)
            context = context[:, 0]
            weights = tf.reduce_mean(attention[:, :, 0, :], axis=1)
        context = self.context_norm(context)
        strength = self.strength(tf.concat([condition, context], axis=-1))
        window_weights = tf.reduce_sum(tf.reshape(weights, [-1, 4, height * width]), axis=-1)
        return context, window_weights, strength, weights


def build_model(settings):
    ground = tf.keras.Input(settings['ground_shape'], name='ground')
    satellite = tf.keras.Input(settings['satellite_shape'], name='satellite')
    patches = tf.keras.Input((4, *settings['satellite_shape']), name='satellite_patches')
    ground_map = spatial_encoder(settings, 'ground')(ground)
    encoder = spatial_encoder(settings, 'satellite')
    encoder._name = 'satellite_encoder'
    full_map = encoder(satellite)
    projection = tf.keras.layers.Dense(256, name='satellite_projection')
    full = Position(name='satellite_position_0')(tf.keras.layers.AveragePooling2D(2)(projection(full_map)))
    full_tokens = tf.keras.layers.Reshape((-1, 256))(full)
    ground_tokens = tf.keras.layers.Reshape((-1, 256))(Position(name='ground_position')(
        tf.keras.layers.Dense(256, name='ground_projection')(ground_map)))
    target = SatelliteModulation(name='satellite_modulation')([ground_tokens, full_tokens])
    g = tf.keras.layers.LayerNormalization(epsilon=1e-5, name='ground_context_norm')(
        tf.keras.layers.GlobalAveragePooling1D()(target))
    s = tf.keras.layers.LayerNormalization(epsilon=1e-5, name='satellite_context_norm')(
        tf.keras.layers.GlobalAveragePooling1D()(full_tokens))
    # 逐块调用共享编码器，保留所有切片的训练梯度。
    local = []
    for index in range(4):
        feature = projection(encoder(patches[:, index]))
        local.append(feature)
    tokens = tf.stack(local, axis=1)
    context, weights, strength, spatial_weights = PatchGate(settings['patch_pooling'], name='patch_gate')([g, s, tokens])
    local_context = tf.keras.layers.Dense(256, activation='gelu', name='satellite_fusion')(context)
    satellite_context = s + strength * local_context
    joint = tf.keras.layers.Concatenate(name='joint_context')([g, satellite_context, g * satellite_context])
    hidden = tf.keras.layers.Dense(256, activation='gelu', name='joint_projection')(joint)
    outputs = {'final': tf.keras.layers.Activation('linear', name='final')(classifier('shared_classifier')(hidden)),
        'satellite_aux': tf.keras.layers.Activation('linear', name='satellite_aux')(
            classifier('satellite_classifier')(tf.keras.layers.Concatenate()([
                s, tf.reduce_mean(tokens, axis=(1, 2, 3))])))}
    model = tf.keras.Model({'ground': ground, 'satellite': satellite, 'satellite_patches': patches}, outputs,
                           name='est_patch_gate')
    return model
