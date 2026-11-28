import math
from functools import lru_cache
import os
from pathlib import Path
import uuid
import time

import numpy as np
import tensorflow as tf

from common import read_json, sha256, write_json
from models import parameter_variables


def moderate_protection(labels, before, after, tolerance):
    reference = tf.stop_gradient(before)
    correct = tf.cast((labels == 1) & (tf.argmax(reference, axis=-1, output_type=tf.int32) == 1), tf.float32)
    return correct * tf.nn.relu(reference[:, 1] - after[:, 1] - tolerance)


def moderate_eligibility(logs):
    values = {name: float(logs[name]) for name in (
        'val_base_moderate_recall', 'val_base_moderate_f1',
        'val_final_moderate_recall', 'val_final_moderate_f1')}
    if not np.isfinite(list(values.values())).all():
        raise ValueError('Moderate 验证指标必须为有限数值')
    eligible = (values['val_final_moderate_recall'] >= values['val_base_moderate_recall']
                and values['val_final_moderate_f1'] >= values['val_base_moderate_f1'])
    return eligible, values


class AccumulatingModel(tf.keras.Model):
    def __init__(self, functional, samples, global_batch=12, microbatch=2):
        super().__init__(inputs=functional.input, outputs=functional.output, name=functional.name)
        self.samples = samples
        self.global_batch = global_batch
        self.microbatch = microbatch
        self.gate_names = functional.gate_names
        self.backbone_multipliers = functional.backbone_multipliers
        self.kernel_refs = functional.kernel_refs
        self.diagnostics = functional.diagnostics
        self.protection_tracker = tf.keras.metrics.Mean(name='moderate_protection_loss')
        self.regularization_tracker = tf.keras.metrics.Mean(name='kernel_l2_loss')
        self.objective_tracker = tf.keras.metrics.Mean(name='total_objective')

    def objective(self, x, y, training):
        prediction = self(x, training=training)
        replicas = self.distribute_strategy.num_replicas_in_sync
        classification = self.compiled_loss(y, prediction, regularization_losses=self.losses)
        labels = tf.cast(tf.reshape(y['final'], [-1]), tf.int32)
        protection = tf.reduce_mean(moderate_protection(labels, prediction['base'], prediction['final'],
                                                        self.objective_settings['protection_tolerance']))
        regularization = .5 * self.objective_settings['kernel_l2'] * tf.add_n([
            tf.reduce_sum(tf.square(variable)) for variable in self.trainable_variables if variable.ref() in self.kernel_refs])
        extra = protection * self.objective_settings['lambda_protection'] + regularization
        count = tf.cast(tf.shape(y['final'])[0], tf.float32)
        self.protection_tracker.update_state(protection, sample_weight=count)
        self.regularization_tracker.update_state(regularization, sample_weight=count)
        self.objective_tracker.update_state(classification * replicas + extra, sample_weight=count)
        self.compiled_metrics.update_state(y, prediction)
        return classification + extra / replicas

    def test_step(self, data):
        x, y = data
        self.objective(x, y, training=False)
        return {metric.name: metric.result() for metric in self.metrics}

    def train_step(self, data):
        x, y = data
        for name in self.gate_names:
            gate = self.get_layer(name)
            gate.progress.assign(tf.cast(self.optimizer.iterations, tf.float32) / gate.steps_per_epoch)
        replicas = self.distribute_strategy.num_replicas_in_sync
        local_count = tf.shape(y['final'])[0]
        context = tf.distribute.get_replica_context()
        global_count = context.all_reduce('sum', local_count)
        tf.debugging.assert_less_equal(global_count, self.global_batch)

        def body(index, *accumulated):
            end = tf.minimum(index + self.microbatch, local_count)
            current_x = {key: value[index:end] for key, value in x.items()}
            current_y = {key: value[index:end] for key, value in y.items()}
            with tf.GradientTape() as tape:
                loss = self.objective(current_x, current_y, training=True)
                loss *= tf.cast(replicas * (end - index), loss.dtype) / tf.cast(global_count, loss.dtype)
                tf.debugging.check_numerics(loss, '训练损失出现非有限数值')
                differentiated_loss = (self.optimizer.get_scaled_loss(loss)
                                       if isinstance(self.optimizer, tf.keras.mixed_precision.LossScaleOptimizer)
                                       else loss)
            gradients = tape.gradient(differentiated_loss, self.trainable_variables)
            if any(value is None for value in gradients):
                missing = [v.name for v, g in zip(self.trainable_variables, gradients) if g is None]
                raise ValueError(f'可训练参数没有梯度: {missing}')
            if isinstance(self.optimizer, tf.keras.mixed_precision.LossScaleOptimizer):
                gradients = self.optimizer.get_unscaled_gradients(gradients)
            gradients = [gradient * self.backbone_multipliers.get(variable.ref(), 1.0)
                         for variable, gradient in zip(self.trainable_variables, gradients)]
            return (end, *[a + g for a, g in zip(accumulated, gradients)])

        initial = (tf.constant(0), *[tf.zeros_like(v) for v in self.trainable_variables])
        result = tf.while_loop(lambda index, *values: index < local_count, body, initial,
                               parallel_iterations=1)
        gradients = result[1:]
        for gradient in gradients:
            tf.debugging.check_numerics(gradient, '累计梯度出现非有限数值')
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        return {metric.name: metric.result() for metric in self.metrics}


class Checkpoints(tf.keras.callbacks.Callback):
    def __init__(self, model, directory, run_config, selection, resume=None):
        super().__init__()
        self.set_model(model)
        self.directory = Path(directory)
        self.run_config = run_config
        self.selection = selection
        self.best = -math.inf
        self.best_epoch = 0
        self.completed = 0
        self.selected_digest = None
        self.selection_diagnostics = None
        self.best_file = self.directory / 'selected.h5'
        optimizer = (model.optimizer.inner_optimizer
                     if isinstance(model.optimizer, tf.keras.mixed_precision.LossScaleOptimizer)
                     else model.optimizer)
        optimizer._create_all_weights(model.trainable_variables)
        parameters = parameter_variables(model)
        weights = tf.train.Checkpoint(**{f'weight_{i}': v for i, v in enumerate(parameters)})
        self.checkpoint = tf.train.Checkpoint(weights=weights, optimizer=model.optimizer)
        _ = self.checkpoint.save_counter
        self.signature = [[list(v.shape), v.dtype.name] for v in parameters]
        self.latest = self.directory / 'latest'
        self.latest.mkdir()
        if resume is not None:
            self.restore(Path(resume))

    def restore(self, source):
        pointer = read_json(source / 'latest' / 'current.json')
        bundle = (source / 'latest' / pointer['directory']).resolve(strict=True)
        if bundle.parent != (source / 'latest').resolve():
            raise ValueError('续训快照超出指定目录')
        state = read_json(bundle / 'state.json')
        if (state['run_config'] != self.run_config or state['signature'] != self.signature
                or state['tensorflow'] != tf.__version__):
            raise ValueError('续训配置、环境、数据或权重结构不一致')
        self.checkpoint.restore(str(bundle / 'checkpoint')).assert_consumed()
        self.completed = state['completed_epochs']
        self.best = state['best_score'] if state['best_score'] is not None else -math.inf
        self.best_epoch = state['selected_epoch']
        self.selection_diagnostics = state['selection_diagnostics']
        expected_steps = self.completed * self.run_config['optimizer_steps_per_epoch']
        if int(self.model.optimizer.iterations.numpy()) != expected_steps:
            raise ValueError('续训 optimizer 步数与完整轮次不一致')
        if state['selected_sha256'] is not None:
            import shutil
            if sha256(bundle / 'selected.h5') != state['selected_sha256']:
                raise ValueError('续训 selected 权重指纹不一致')
            shutil.copyfile(bundle / 'selected.h5', self.best_file)
            self.selected_digest = state['selected_sha256']

    def on_epoch_end(self, epoch, logs=None):
        checkpoint_started = time.monotonic()
        metric_name = 'val_final_accuracy' if len(self.model.output) > 1 else 'val_accuracy'
        score = float(logs[metric_name]) if self.selection else 0.0
        if not np.isfinite(list(logs.values())).all():
            raise ValueError('训练或验证指标包含非有限数值')
        eligible, diagnostics = moderate_eligibility(logs) if self.selection else (True, None)
        selected = eligible and score > self.best if self.selection else epoch + 1 == self.run_config['stop_epoch']
        if selected:
            temporary = self.directory / f'.selected-{uuid.uuid4().hex}.h5'
            self.model.save_weights(str(temporary))
            os.replace(temporary, self.best_file)
            self.selected_digest = sha256(self.best_file)
            self.best = score
            self.best_epoch = epoch + 1
            self.selection_diagnostics = diagnostics
        self.completed = epoch + 1
        bundle = self.latest / f'epoch-{self.completed:04d}-{uuid.uuid4().hex}'
        bundle.mkdir()
        self.checkpoint.write(str(bundle / 'checkpoint'))
        digest = None
        if self.best_file.exists():
            os.link(self.best_file, bundle / 'selected.h5')
            digest = self.selected_digest
        write_json(bundle / 'state.json', {
            'run_config': self.run_config, 'signature': self.signature,
            'tensorflow': tf.__version__, 'completed_epochs': self.completed,
            'optimizer_steps': int(self.model.optimizer.iterations.numpy()),
            'best_score': self.best if math.isfinite(self.best) else None,
            'selected_epoch': self.best_epoch, 'selected_sha256': digest,
            'selection_diagnostics': self.selection_diagnostics})
        write_json(self.latest / 'current.json', {'directory': bundle.name}, replace=True)
        write_json(self.directory / 'progress.json', {'completed_epochs': self.completed,
                   'selected_epoch': self.best_epoch,
                   'best_validation_accuracy': self.best if self.selection else None,
                   'moderate_eligible': eligible, 'moderate_validation': diagnostics,
                   'logs': {key: float(value) for key, value in logs.items()}},
                   replace=True)
        retained = self.directory / 'retained_checkpoints'
        retained.mkdir(exist_ok=True)
        for previous in self.latest.glob('epoch-*'):
            if previous != bundle:
                if previous.resolve().parent != self.latest.resolve() or not previous.is_dir():
                    raise ValueError('快照清理路径无效')
                previous.rename(retained / previous.name)
        if (self.selection and self.completed - self.best_epoch >=
                self.run_config['settings']['early_stopping_patience']):
            self.model.stop_training = True
        self.model.last_checkpoint_seconds = time.monotonic() - checkpoint_started


class Timing(tf.keras.callbacks.Callback):
    def __init__(self, directory):
        super().__init__()
        self.directory = Path(directory)
        self.records = []

    def on_epoch_begin(self, epoch, logs=None):
        self.started = time.monotonic()
        self.validation_seconds = 0.0
        self.batch_seconds = []

    def on_train_batch_begin(self, batch, logs=None):
        self.batch_started = time.monotonic()

    def on_train_batch_end(self, batch, logs=None):
        self.batch_seconds.append(time.monotonic() - self.batch_started)

    def on_test_begin(self, logs=None):
        self.validation_started = time.monotonic()

    def on_test_end(self, logs=None):
        self.validation_seconds = time.monotonic() - self.validation_started

    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.monotonic() - self.started
        record = {'epoch': epoch + 1, 'epoch_seconds': elapsed,
                  'train_batches_seconds': sum(self.batch_seconds),
                  'validation_seconds': self.validation_seconds,
                  'median_batch_seconds': float(np.median(self.batch_seconds)),
                  'checkpoint_seconds': self.model.last_checkpoint_seconds}
        self.records.append(record)
        write_json(self.directory / 'timing.json', self.records, replace=True)
        print('EPOCH_TIMING', record, flush=True)


@lru_cache(maxsize=1)
def configure_devices(gpus):
    devices = tf.config.list_physical_devices('GPU')
    if len(devices) != gpus:
        raise RuntimeError(f'要求 {gpus} 张 GPU，实际发现 {devices}')
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.set_soft_device_placement(True)
    return tf.distribute.MirroredStrategy() if gpus else tf.distribute.get_strategy()
