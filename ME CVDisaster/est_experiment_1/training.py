import math
import os
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
import tensorflow as tf

from common import read_json, sha256, write_json


def configure_devices(gpus):
    devices = tf.config.list_physical_devices('GPU')
    if len(devices) != gpus:
        raise RuntimeError(f'要求 {gpus} 张 GPU，实际发现 {devices}')
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.set_soft_device_placement(True)
    return tf.distribute.MirroredStrategy() if gpus else tf.distribute.get_strategy()


class Checkpoints(tf.keras.callbacks.Callback):
    def __init__(self, model, directory, run_config, selection, resume=None):
        super().__init__()
        self.set_model(model)
        self.directory, self.run_config, self.selection = Path(directory), run_config, selection
        self.best, self.best_epoch, self.completed = -math.inf, 0, 0
        self.best_file = self.directory / 'selected.h5'
        model.optimizer._create_all_weights(model.trainable_variables)
        self.parameters = list(model.weights)
        weights = tf.train.Checkpoint(**{f'weight_{i}': v for i, v in enumerate(self.parameters)})
        self.checkpoint = tf.train.Checkpoint(weights=weights, optimizer=model.optimizer)
        _ = self.checkpoint.save_counter
        self.signature = [[list(v.shape), v.dtype.name] for v in self.parameters]
        self.latest = self.directory / 'latest'
        self.latest.mkdir()
        if resume is not None:
            source = Path(resume)
            pointer = read_json(source / 'latest/current.json')
            bundle = (source / 'latest' / pointer['directory']).resolve(strict=True)
            if bundle.parent != (source / 'latest').resolve():
                raise ValueError('检查点目录无效')
            state = read_json(bundle / 'state.json')
            if (state['run_config'] != run_config or state['signature'] != self.signature
                    or state['tensorflow'] != tf.__version__):
                raise ValueError('恢复配置、源码、数据或环境不一致')
            self.checkpoint.restore(str(bundle / 'checkpoint')).assert_consumed()
            self.completed, self.best_epoch = state['completed_epochs'], state['selected_epoch']
            self.best = state['best_score'] if state['best_score'] is not None else -math.inf
            if int(model.optimizer.iterations.numpy()) != self.completed * run_config['steps']:
                raise ValueError('恢复更新步数与轮次不一致')
            if state['selected_sha256'] is not None:
                if sha256(bundle / 'selected.h5') != state['selected_sha256']:
                    raise ValueError('选定权重指纹不一致')
                shutil.copyfile(bundle / 'selected.h5', self.best_file)

    def on_epoch_begin(self, epoch, logs=None):
        self.started = time.monotonic()

    def on_train_batch_end(self, batch, logs=None):
        if not np.isfinite(list(logs.values())).all():
            raise FloatingPointError('训练指标出现非有限数值')

    def on_epoch_end(self, epoch, logs=None):
        if not np.isfinite(list(logs.values())).all():
            raise FloatingPointError('训练或验证指标出现非有限数值')
        score = float(logs[self.run_config.get('selection_metric', 'val_accuracy')]) if self.selection else 0.
        selected = score > self.best if self.selection else epoch + 1 == self.run_config['stop_epoch']
        if selected:
            temporary = self.directory / f'.selected-{uuid.uuid4().hex}.h5'
            self.model.save_weights(str(temporary))
            os.replace(temporary, self.best_file)
            self.best, self.best_epoch = score, epoch + 1
        self.completed = epoch + 1
        bundle = self.latest / f'epoch-{self.completed:04d}'
        bundle.mkdir()
        self.checkpoint.write(str(bundle / 'checkpoint'))
        digest = None
        if self.best_file.exists():
            os.link(self.best_file, bundle / 'selected.h5')
            digest = sha256(self.best_file)
        state = {'run_config': self.run_config, 'signature': self.signature, 'tensorflow': tf.__version__,
            'completed_epochs': self.completed, 'selected_epoch': self.best_epoch,
            'best_score': self.best if math.isfinite(self.best) else None, 'selected_sha256': digest}
        write_json(bundle / 'state.json', state)
        write_json(self.latest / 'current.json', {'directory': bundle.name}, replace=True)
        write_json(self.directory / 'progress.json', {**state, 'logs': {k: float(v) for k, v in logs.items()},
            'epoch_seconds': time.monotonic() - self.started}, replace=True)
