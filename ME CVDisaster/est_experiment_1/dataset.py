from pathlib import Path

import tensorflow as tf

from common import image_path, load_manifest, read_csv
from conditions import gaussian_image, noise_image, wrong_permutation
from models import modalities


def read_split(directory, split):
    load_manifest(directory)
    rows = read_csv(Path(directory) / f'{split}.csv')
    if not rows or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('目标清单为空或 ID 重复')
    return rows


def make_dataset(rows, settings, variant, condition='paired', condition_seed=42):
    names = modalities(variant)
    if condition not in ('paired', 'wrong', 'zero', 'noise', 'gaussian'):
        raise ValueError('卫星条件无效')
    if condition != 'paired' and 'satellite' not in names:
        raise ValueError('街景模型只接受 paired 条件')
    other = [rows[index] for index in wrong_permutation(len(rows), condition_seed)] if condition == 'wrong' else rows
    paths = {name: [image_path(settings['data_root'], row[name]) for row in (other if name == 'satellite' else rows)]
             for name in names}
    labels = [int(row['label']) for row in rows]
    ids = [int(row['sample_id']) for row in rows]

    def decode(paths, label, sample_id):
        result = {}
        for name in names:
            shape = settings[f'{name}_shape']
            if name == 'satellite' and condition == 'zero':
                image = tf.zeros(shape, tf.float32)
            elif name == 'satellite' and condition in ('noise', 'gaussian'):
                generator = noise_image if condition == 'noise' else gaussian_image
                image = tf.numpy_function(lambda item: generator(item, condition_seed, shape), [sample_id], tf.float32)
                image.set_shape(shape)
            else:
                image = tf.image.resize(tf.io.decode_png(tf.io.read_file(paths[name]), channels=3), shape[:2])
            result[name] = image
        return result, label

    # 沿用原复现的固定遍历顺序及 decode/resize，不增加训练增强。
    data = tf.data.Dataset.from_tensor_slices((paths, labels, ids))
    options = tf.data.Options()
    options.experimental_deterministic = True
    options.threading.private_threadpool_size = 4
    return data.map(decode, num_parallel_calls=4).batch(settings['batch_size']).with_options(options).prefetch(1)
