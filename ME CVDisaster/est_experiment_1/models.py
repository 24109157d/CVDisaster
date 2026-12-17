import math

import tensorflow as tf
from gcvit import GCViTTiny

from common import sha256


VARIANTS = ('full', 'ground', 'satellite')


def modalities(variant):
    if variant not in VARIANTS:
        raise ValueError(f'未知模型: {variant}')
    return ('ground', 'satellite') if variant == 'full' else (variant,)


def encoder(settings, backbone, shape, name):
    key = 'gcvit' if backbone == 'gcvit_tiny' else 'convnext'
    if backbone not in ('gcvit_tiny', 'convnext_tiny'):
        raise ValueError('未知编码器')
    if sha256(settings[f'{key}_weights']) != settings[f'{key}_sha256']:
        raise ValueError(f'{backbone} 预训练权重指纹不一致')
    if backbone == 'gcvit_tiny':
        # 通过明确的本地文件加载同一官方权重，计算节点无需下载。
        model = GCViTTiny(input_shape=tuple(shape), pretrain=False, resize_query=True)
        model.load_weights(settings['gcvit_weights'])
        model.reset_classifier(num_classes=0, head_act=None)
        model._name = name
        return model
    return tf.keras.applications.ConvNeXtTiny(input_shape=tuple(shape), include_top=False,
        include_preprocessing=True, pooling='avg', weights=settings['convnext_weights'])


def build_model(settings, variant='full'):
    if settings['architecture_version'] == 'est_patch_gate':
        if variant != 'full':
            raise ValueError('切片模型需要街景与卫星输入')
        from patch_model import build_model as patch_model
        return patch_model(settings)
    if settings['architecture_version'] == 'est_4490600_base':
        from restored import build_model as restored_model
        return restored_model(settings, variant)
    inputs, features = {}, []
    for modality in modalities(variant):
        inputs[modality] = tf.keras.Input(settings[f'{modality}_shape'], name=modality)
        backbone = encoder(settings, 'gcvit_tiny', settings[f'{modality}_shape'],
                           'svi' if modality == 'ground' else 'sat')
        features.append(backbone(inputs[modality]))
    joined = tf.keras.layers.Concatenate(name='concat')(features) if len(features) == 2 else features[0]
    hidden = tf.keras.layers.Dense(64, activation=tf.keras.layers.LeakyReLU(), name='classifier')(joined)
    hidden = tf.keras.layers.Dropout(.2, name='dropout')(hidden)
    output = tf.keras.layers.Dense(3, activation='softmax', name='probabilities')(hidden)
    return tf.keras.Model(inputs, output, name=f'est_{variant}')


class WarmUpCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, settings, steps):
        super().__init__()
        self.base, self.start = settings['learning_rate'], settings['warmup_learning_rate']
        self.warmup, self.total = settings['warmup_steps'], steps * settings['epochs']
        if self.total <= self.warmup:
            raise ValueError('总更新步数必须大于预热步数')

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        decay = .5 * self.base * (1 + tf.cos(math.pi * (step - self.warmup) / (self.total - self.warmup)))
        warmup = self.start + (self.base - self.start) * step / self.warmup
        return tf.where(step > self.total, 0., tf.where(step < self.warmup, warmup, decay))


def compile_model(model, settings, steps):
    if settings['architecture_version'] in ('est_4490600_base', 'est_patch_gate'):
        from restored import BaseLoss
        losses = {'final': BaseLoss()}
        weights = {'final': 1.}
        metrics = {'final': [tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')]}
        if 'satellite_aux' in model.output_names:
            losses['satellite_aux'] = tf.keras.losses.SparseCategoricalCrossentropy()
            weights['satellite_aux'] = .1
            metrics['satellite_aux'] = [tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')]
        model.compile(optimizer=tf.keras.optimizers.SGD(WarmUpCosine(settings, steps)),
            loss=losses, loss_weights=weights, metrics=metrics)
        return
    model.compile(optimizer=tf.keras.optimizers.SGD(WarmUpCosine(settings, steps)),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')])
