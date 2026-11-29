from pathlib import Path

import tensorflow as tf

from common import image_path, load_manifest, read_csv
from conditions import gaussian_image, noise_image, wrong_permutation
from models import output_names


def read_split(directory, split):
    load_manifest(directory)
    rows = read_csv(Path(directory) / f'{split}.csv')
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('目标清单出现重复 ID')
    return rows


def augment(image, sample_id, epoch, settings, modality):
    seed = tf.constant([settings['seed'] + modality, 0], tf.int32)
    seed = tf.random.experimental.stateless_fold_in(seed, tf.cast(tf.math.floormod(sample_id, 2147483647), tf.int32))
    seed = tf.random.experimental.stateless_fold_in(seed, tf.cast(epoch, tf.int32))
    seeds = tf.random.experimental.stateless_split(seed, 3)
    image = tf.image.stateless_random_flip_left_right(image, seeds[0])
    image = tf.image.stateless_random_brightness(image, settings['brightness_delta'] * 255, seeds[1])
    image = tf.image.stateless_random_contrast(image, settings['contrast_lower'], settings['contrast_upper'], seeds[2])
    return tf.clip_by_value(image, 0.0, 255.0)


def make_dataset(directory, split, settings, variant, batch_size, condition='paired',
                 condition_seed=42, sample_ids=None, training=False, start_epoch=0, end_epoch=None):
    rows = read_split(directory, split)
    if sample_ids is not None:
        chosen = set(sample_ids)
        if len(chosen) != len(sample_ids) or not chosen.issubset({row['sample_id'] for row in rows}):
            raise ValueError('验证子集包含重复或未知目标')
        rows = [row for row in rows if row['sample_id'] in chosen]
    if not rows:
        raise ValueError('图片集合为空')
    names = output_names(variant)
    if condition not in ('paired', 'wrong', 'noise', 'gaussian', 'zero'):
        raise ValueError(f'未知卫星输入条件: {condition}')
    if training and (split not in ('train', 'refit') or condition != 'paired'):
        raise ValueError('训练增强只允许用于正确配对的训练集合')
    satellite_rows = [rows[index] for index in wrong_permutation(len(rows), condition_seed)] if condition == 'wrong' else rows
    payload = {'ground': tf.constant([image_path(settings['data_root'], row['ground']) for row in rows]),
               'sample_id': tf.constant([int(row['sample_id']) for row in rows], tf.int64)}
    if variant == 'full':
        payload['satellite'] = tf.constant([image_path(settings['data_root'], row['satellite']) for row in satellite_rows])
    labels = tf.constant([int(row['label']) for row in rows], tf.int64)

    def load(path, shape):
        return tf.image.resize(tf.io.decode_png(tf.io.read_file(path), channels=3), shape[:2])

    def decode(index, epoch):
        sample_id = tf.gather(payload['sample_id'], index)
        result = {'ground': load(tf.gather(payload['ground'], index), settings['ground_shape'])}
        if variant == 'no_satellite':
            if training:
                result['ground'] = augment(result['ground'], sample_id, epoch, settings, 0)
            label = tf.gather(labels, index)
            return result, {name: label for name in names}
        if condition in ('noise', 'gaussian'):
            generator = noise_image if condition == 'noise' else gaussian_image
            satellite = tf.numpy_function(lambda item: generator(item, condition_seed, settings['satellite_shape']),
                                          [sample_id], tf.float32)
            satellite.set_shape(settings['satellite_shape'])
        elif condition == 'zero':
            satellite = tf.zeros(settings['satellite_shape'], tf.float32)
        else:
            satellite = load(tf.gather(payload['satellite'], index), settings['satellite_shape'])
        result['satellite'] = satellite
        if training:
            result = {name: augment(image, sample_id, epoch, settings, modality)
                      for modality, (name, image) in enumerate(result.items())}
        label = tf.gather(labels, index)
        return result, {name: label for name in names}

    def epoch_dataset(epoch):
        indices = tf.range(len(rows))
        if training:
            indices = tf.random.experimental.stateless_shuffle(indices, tf.stack([
                tf.cast(settings['seed'], tf.int32), tf.cast(epoch, tf.int32)]))
        data = tf.data.Dataset.from_tensor_slices(indices)
        data = data.map(lambda index: decode(index, epoch), num_parallel_calls=settings['data_parallel_calls'])
        return data.batch(batch_size, drop_remainder=False)

    if training:
        end_epoch = settings['epochs'] if end_epoch is None else end_epoch
        if not 0 <= start_epoch < end_epoch <= settings['epochs']:
            raise ValueError('训练数据的起始与结束轮次无效')
        dataset = tf.data.Dataset.range(start_epoch, end_epoch).flat_map(epoch_dataset)
    else:
        dataset = epoch_dataset(tf.constant(0, tf.int64))
    options = tf.data.Options()
    options.experimental_deterministic = True
    options.threading.private_threadpool_size = settings['data_parallel_calls']
    return dataset.with_options(options).prefetch(2), rows
