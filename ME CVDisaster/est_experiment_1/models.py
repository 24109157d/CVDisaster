import math

import tensorflow as tf
from keras.applications.convnext import LayerScale

from common import sha256


VARIANTS = ('full', 'no_satellite')


def output_names(variant='full'):
    if variant not in VARIANTS:
        raise ValueError(f'未知模型: {variant}')
    return ('base', 'final', 'context_aux', 'satellite_aux') if variant == 'full' else ('base', 'final')


class PrecisionLayerScale(LayerScale):
    def call(self, inputs):
        return inputs * tf.cast(self.gamma, inputs.dtype)


def precision_layer(layer):
    if isinstance(layer, tf.keras.Model):
        return tf.keras.models.clone_model(layer, clone_function=precision_layer)
    config = layer.get_config()
    if isinstance(layer, tf.keras.layers.InputLayer):
        return layer.__class__.from_config(config)
    config['dtype'] = 'float32' if isinstance(layer, tf.keras.layers.Normalization) else 'mixed_float16'
    return (PrecisionLayerScale if isinstance(layer, LayerScale) else layer.__class__).from_config(config)


def residual_output(backbone, stage, block):
    identity = backbone.get_layer(f'convnext_tiny_stage_{stage}_block_{block}_identity')
    consumers = [layer for layer in backbone.layers
                 if any(value is identity.output for node in layer._inbound_nodes for value in node.keras_inputs)]
    if len(consumers) != 1 or consumers[0].get_config().get('function') != '__operators__.add':
        raise ValueError('ConvNeXt 阶段的残差输出结构不一致')
    return consumers[0].output


class Encoder(tf.keras.layers.Layer):
    def __init__(self, shape, settings, first_trainable_stage, **kwargs):
        super().__init__(**kwargs)
        tf.keras.mixed_precision.set_global_policy('float32')
        backbone = tf.keras.applications.ConvNeXtTiny(include_top=False, include_preprocessing=True,
            pooling=None, weights=settings['initial_weights'], input_shape=tuple(shape))
        tf.keras.mixed_precision.set_global_policy(settings['precision_policy'])
        if settings['precision_policy'] == 'mixed_float16':
            mixed = tf.keras.models.clone_model(backbone, clone_function=precision_layer)
            mixed.set_weights(backbone.get_weights())
            backbone = mixed
        features = [residual_output(backbone, 1, 2), residual_output(backbone, 2, 8), backbone.output]
        expected = [(shape[0] // stride, shape[1] // stride, channels)
                    for stride, channels in ((8, 192), (16, 384), (32, 768))]
        if [tuple(value.shape[1:]) for value in features] != expected:
            raise ValueError('ConvNeXt 多阶段特征尺寸不一致')
        self.backbone = tf.keras.Model(backbone.input, features, name=f'{self.name}_features')
        for layer in self.backbone.layers:
            frozen = ('_stem' in layer.name or isinstance(layer, (tf.keras.layers.InputLayer,
                                                                 tf.keras.layers.Normalization)))
            frozen |= any(f'_stage_{stage}_' in layer.name for stage in range(first_trainable_stage - 1))
            frozen |= any(layer.name.endswith(f'_downsampling_block_{stage - 2}')
                          for stage in range(2, first_trainable_stage))
            layer.trainable = not frozen

    def call(self, inputs, training=None):
        return self.backbone(inputs, training=training)


class Position(tf.keras.layers.Layer):
    def __init__(self, seed, **kwargs):
        super().__init__(dtype='float32', **kwargs)
        self.seed = seed

    def build(self, shape):
        self.position = self.add_weight('position', shape=(1, shape[1], shape[2], shape[3]),
            initializer=tf.keras.initializers.RandomNormal(stddev=.02, seed=self.seed))

    def call(self, inputs):
        return inputs + self.position


class AttentionPooling(tf.keras.layers.Layer):
    def __init__(self, dimension, seed, **kwargs):
        super().__init__(dtype='float32', **kwargs)
        self.content = tf.keras.layers.Dense(dimension // 2, activation='tanh', dtype='float32',
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed))
        self.gate = tf.keras.layers.Dense(dimension // 2, activation='sigmoid', dtype='float32',
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 1))
        self.score = tf.keras.layers.Dense(1, use_bias=False, dtype='float32',
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 2))

    def call(self, tokens):
        weight = tf.nn.softmax(self.score(self.content(tokens) * self.gate(tokens)), axis=1)
        return tf.reduce_sum(tokens * weight, axis=1)


class GroundSummary(tf.keras.layers.Layer):
    def __init__(self, settings, **kwargs):
        super().__init__(dtype='float32', **kwargs)
        self.dimension = settings['stage_dimension']
        self.projections = [tf.keras.layers.Dense(self.dimension, dtype='float32',
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=settings['seed'] + 100 + i))
            for i in range(3)]
        self.norms = [tf.keras.layers.LayerNormalization(epsilon=1e-5, dtype='float32') for _ in range(3)]
        self.pools = [AttentionPooling(self.dimension, settings['seed'] + 200 + 3 * i) for i in range(3)]
        self.base_projection = tf.keras.layers.Dense(settings['dimension'], dtype='float32',
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=settings['seed'] + 211))
        self.base_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5, dtype='float32')
        self.combine = tf.keras.layers.Dense(settings['dimension'], activation='gelu', dtype='float32',
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=settings['seed'] + 210))
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-5, dtype='float32')

    def build(self, shape):
        self.multiscale_strength = self.add_weight('multiscale_strength', shape=(),
            initializer=tf.keras.initializers.Constant(0.1))
        super().build(shape)

    def call(self, features):
        base = self.base_norm(self.base_projection(tf.reduce_mean(features[2], axis=[1, 2])))
        summaries = []
        for feature, projection, norm, pool in zip(features, self.projections, self.norms, self.pools):
            projected = norm(projection(feature))
            summaries.append(pool(tf.reshape(projected, [-1, projected.shape[1] * projected.shape[2], self.dimension])))
        multiscale = self.combine(tf.concat(summaries, axis=-1))
        return self.norm(base + tf.tanh(self.multiscale_strength) * multiscale)


class SatelliteTokens(tf.keras.layers.Layer):
    def __init__(self, settings, **kwargs):
        super().__init__(dtype='float32', **kwargs)
        self.dimension = settings['stage_dimension']
        self.projections = [tf.keras.layers.Dense(self.dimension, dtype='float32',
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=settings['seed'] + 110 + i))
            for i in range(2)]
        self.positions = [Position(settings['seed'] + 120 + i) for i in range(2)]
        self.global_pool = tf.keras.layers.AveragePooling2D(2, dtype='float32')

    def call(self, features):
        scales = [features[1], self.global_pool(features[2])]
        tokens = []
        for feature, projection, position in zip(scales, self.projections, self.positions):
            value = position(projection(feature))
            tokens.append(tf.reshape(value, [-1, value.shape[1] * value.shape[2], self.dimension]))
        return tf.concat(tokens, axis=1)


class SatelliteContext(tf.keras.layers.Layer):
    def __init__(self, settings, **kwargs):
        super().__init__(dtype='float32', **kwargs)
        self.local_count = (settings['satellite_shape'][0] // 16) * (settings['satellite_shape'][1] // 16)
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-5, dtype='float32')
        self.local_pool = AttentionPooling(settings['stage_dimension'], settings['seed'] + 320)
        self.global_pool = AttentionPooling(settings['stage_dimension'], settings['seed'] + 323)
        self.global_projection = tf.keras.layers.Dense(settings['dimension'], dtype='float32',
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=settings['seed'] + 310))
        self.global_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5, dtype='float32')
        self.context_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5, dtype='float32')
        self.reader = tf.keras.layers.MultiHeadAttention(settings['heads'],
            settings['attention_dimension'] // settings['heads'], output_shape=settings['dimension'], dtype='float32')

    def call(self, inputs, training=None):
        ground, satellite = inputs
        tokens = self.norm(satellite)
        local_summary = self.local_pool(tokens[:, :self.local_count])
        region_summary = self.global_pool(tokens[:, self.local_count:])
        global_summary = self.global_norm(self.global_projection(tf.concat([local_summary, region_summary], axis=-1)))
        result, scores = self.reader(ground[:, None], tokens, training=training,
                                     return_attention_scores=True)
        return self.context_norm(tf.cast(result[:, 0], tf.float32) + global_summary), scores[:, :, 0], global_summary


class UncertaintyGate(tf.keras.layers.Layer):
    def __init__(self, settings, **kwargs):
        super().__init__(dtype='float32', **kwargs)
        self.start, self.end = settings['gate_start_epoch'], settings['gate_full_epoch']
        self.steps_per_epoch = 1
        self.hidden = tf.keras.layers.Dense(32, activation='gelu', dtype='float32',
            kernel_initializer=tf.keras.initializers.GlorotUniform(seed=settings['seed'] + 301))
        self.route = tf.keras.layers.Dense(3, dtype='float32',
            kernel_initializer=tf.keras.initializers.RandomNormal(0, .02, seed=settings['seed'] + 302))

    def build(self, shape):
        self.slope = self.add_weight('slope', shape=(), initializer=tf.keras.initializers.Constant(1.0))
        self.intercept = self.add_weight('intercept', shape=(), initializer=tf.keras.initializers.Constant(-2.0))
        self.progress = self.add_weight('progress', shape=(), initializer='zeros', trainable=False)

    def call(self, inputs):
        probability, external_probability, features = inputs
        probability = tf.stop_gradient(tf.clip_by_value(probability, 1e-7, 1.0))
        external_probability = tf.stop_gradient(tf.clip_by_value(external_probability, 1e-7, 1.0))
        uncertainty = -tf.reduce_sum(probability * tf.math.log(probability), axis=-1, keepdims=True) / math.log(3)
        mixture = .5 * (probability + external_probability)
        disagreement = .5 * tf.reduce_sum(probability * tf.math.log(probability / mixture)
            + external_probability * tf.math.log(external_probability / mixture), axis=-1, keepdims=True)
        context = tf.concat([features, disagreement, tf.reduce_max(external_probability, axis=-1, keepdims=True)], -1)
        raw = tf.sigmoid(self.route(self.hidden(context)) + tf.nn.softplus(self.slope) * uncertainty + self.intercept)
        release = tf.clip_by_value((self.progress - self.start) / (self.end - self.start), 0.0, 1.0)
        return release * raw, raw


class ClassificationLoss(tf.keras.losses.Loss):
    def __init__(self, ordinal_weight, boundary_weights, class_weights=(1.0, 1.0, 1.0)):
        super().__init__(name='classification_ordinal')
        self.ordinal_weight, self.boundary_weights, self.class_weights = ordinal_weight, boundary_weights, class_weights

    def call(self, labels, probability):
        labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
        ce = tf.keras.losses.sparse_categorical_crossentropy(labels, probability)
        cumulative = tf.cumsum(probability, axis=-1)[:, :2]
        expected = tf.cast(labels[:, None] <= tf.range(2)[None, :], probability.dtype)
        ordinal = .5 * tf.reduce_sum(tf.square(cumulative - expected) * tf.cast(self.boundary_weights, probability.dtype), -1)
        return tf.gather(tf.constant(self.class_weights, dtype=ce.dtype), labels) * (ce + self.ordinal_weight * ordinal)


class ModerateMetric(tf.keras.metrics.Metric):
    def __init__(self, score, **kwargs):
        super().__init__(name=f'moderate_{score}', dtype='float32', **kwargs)
        if score not in ('recall', 'f1'):
            raise ValueError('Moderate 指标类型无效')
        self.score = score
        self.matrix = self.add_weight('matrix', shape=(3, 3), initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        labels = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        predicted = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        weight = None if sample_weight is None else tf.cast(tf.reshape(sample_weight, [-1]), tf.float32)
        self.matrix.assign_add(tf.math.confusion_matrix(labels, predicted, num_classes=3, weights=weight, dtype=tf.float32))

    def result(self):
        correct, actual = self.matrix[1, 1], tf.reduce_sum(self.matrix[1])
        denominator = actual if self.score == 'recall' else actual + tf.reduce_sum(self.matrix[:, 1])
        return tf.math.divide_no_nan(correct if self.score == 'recall' else 2 * correct, denominator)

    def reset_state(self):
        self.matrix.assign(tf.zeros_like(self.matrix))


def classifier(name, seed):
    return tf.keras.Sequential([
        tf.keras.layers.Dense(64, dtype='float32', kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed)),
        tf.keras.layers.LeakyReLU(dtype='float32'), tf.keras.layers.Dropout(.2, seed=seed + 1, dtype='float32'),
        tf.keras.layers.Dense(3, dtype='float32', kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed + 2))], name=name)


def build_model(settings, variant='full'):
    output_names(variant)
    if sha256(settings['initial_weights']) != settings['initial_sha256']:
        raise ValueError('ConvNeXt-Tiny ImageNet 初始权重指纹不一致')
    tf.keras.mixed_precision.set_global_policy(settings['precision_policy'])
    inputs = {'ground': tf.keras.Input(settings['ground_shape'], name='ground'),
              'satellite': tf.keras.Input(settings['satellite_shape'], name='satellite')}
    ground_encoder = Encoder(settings['ground_shape'], settings, settings['ground_trainable_from_stage'], name='svi')
    ground = GroundSummary(settings, name='ground_summary')(ground_encoder(inputs['ground']))
    base_logits = classifier('ground_classifier', settings['seed'] + 400)(ground)
    base = tf.keras.layers.Softmax(dtype='float32', name='base')(base_logits)
    if variant == 'no_satellite':
        final = tf.keras.layers.Activation('linear', dtype='float32', name='final')(base)
        model = tf.keras.Model({'ground': inputs['ground']}, {'base': base, 'final': final}, name='multiscale_ground')
        model.gate_names = ()
        model.backbone_multipliers = {v.ref(): settings['ground_gradient_multiplier']
                                      for v in ground_encoder.trainable_variables}
        model.diagnostics = {}
        assign_kernel_refs(model)
        return model
    satellite_encoder = Encoder(settings['satellite_shape'], settings, settings['satellite_trainable_from_stage'], name='sat')
    tokens = SatelliteTokens(settings, name='satellite_tokens')(satellite_encoder(inputs['satellite']))
    context, attention, satellite_summary = SatelliteContext(settings, name='satellite_context')([ground, tokens])
    satellite_aux = tf.keras.layers.Softmax(dtype='float32', name='satellite_aux')(
        classifier('satellite_classifier', settings['seed'] + 430)(satellite_summary))
    context_aux = tf.keras.layers.Softmax(dtype='float32', name='context_aux')(
        classifier('context_classifier', settings['seed'] + 410)(context))
    product = tf.keras.layers.Multiply(dtype='float32')([ground, context])
    joint = tf.keras.layers.Concatenate(dtype='float32')([ground, context, product])
    delta = classifier('satellite_correction', settings['seed'] + 420)(joint)
    gate, raw = UncertaintyGate(settings, name='satellite_gate')([base, context_aux, joint])
    bounded = tf.keras.layers.Activation('tanh', dtype='float32')(delta)
    bounded = tf.keras.layers.Rescaling(settings['residual_logit_limit'], dtype='float32')(bounded)
    correction = tf.keras.layers.Multiply(dtype='float32')([gate, bounded])
    logits = tf.keras.layers.Add(dtype='float32')([base_logits, correction])
    final = tf.keras.layers.Softmax(dtype='float32', name='final')(logits)
    model = tf.keras.Model(inputs, {'base': base, 'final': final, 'context_aux': context_aux,
                                   'satellite_aux': satellite_aux}, name='multiscale_satread')
    model.gate_names = ('satellite_gate',)
    model.backbone_multipliers = {
        **{v.ref(): settings['ground_gradient_multiplier'] for v in ground_encoder.trainable_variables},
        **{v.ref(): settings['satellite_gradient_multiplier'] for v in satellite_encoder.trainable_variables}}
    assign_kernel_refs(model)
    model.diagnostics = {'satellite_gate_value': gate, 'satellite_gate_raw': raw,
        'satellite_attention_entropy': -tf.reduce_mean(tf.reduce_sum(
            attention * tf.math.log(tf.clip_by_value(attention, 1e-7, 1)), -1), -1, keepdims=True)}
    return model


def assign_kernel_refs(model):
    trainable = {v.ref() for v in model.trainable_variables}
    kernels = set()
    for layer in model.submodules:
        if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
            kernels.add(layer.depthwise_kernel.ref())
        elif hasattr(layer, 'kernel'):
            kernels.add(layer.kernel.ref())
    model.kernel_refs = frozenset(kernels & trainable)


def prediction_model(model):
    return tf.keras.Model(model.input, {**model.output, **model.diagnostics}, name='satellite_diagnostics')


def parameter_variables(model):
    states = {v.ref() for metric in model.metrics for v in metric.variables}
    return [v for v in model.weights if v.ref() not in states]


class WarmUpCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, settings, steps):
        super().__init__()
        self.base, self.start, self.warmup = settings['learning_rate'], settings['warmup_learning_rate'], settings['warmup_steps']
        self.total = steps * settings['epochs']
        if self.total <= self.warmup:
            raise ValueError('调度总步数必须超过预热步数')

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        decay = self.base * .5 * (1 + tf.cos(math.pi * (step - self.warmup) / (self.total - self.warmup)))
        warmup = self.start + (self.base - self.start) * step / self.warmup
        return tf.where(step > self.total, 0.0, tf.where(step < self.warmup, warmup, decay))


def compile_model(model, settings, steps):
    model.objective_settings = settings
    for name in model.gate_names:
        model.get_layer(name).steps_per_epoch = steps
    losses = {name: ClassificationLoss(settings['lambda_ordinal'] if name == 'final' else 0,
        settings['ordinal_boundary_weights'], settings['class_weights']) for name in model.output}
    metrics = {name: [tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')] for name in losses}
    for name in ('base', 'final'):
        metrics[name] += [ModerateMetric('recall'), ModerateMetric('f1')]
    optimizer = tf.keras.optimizers.SGD(WarmUpCosine(settings, steps))
    if settings['precision_policy'] == 'mixed_float16':
        optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer, dynamic=False, initial_scale=settings['loss_scale'])
    weights = {'base': settings['lambda_base'], 'final': 1.0, 'context_aux': settings['lambda_context'],
               'satellite_aux': settings['lambda_satellite']}
    model.compile(optimizer=optimizer, loss=losses,
        loss_weights={name: weights[name] for name in losses}, metrics=metrics)
