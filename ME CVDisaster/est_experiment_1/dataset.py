from pathlib import Path
import csv
import hashlib
import io

import tensorflow as tf

from common import CLASS_NAMES, EST_REFERENCE_SHA256, image_path, load_manifest, read_csv
from conditions import gaussian_image, noise_image, wrong_permutation
from models import modalities


def read_split(directory, split):
    load_manifest(directory)
    rows = read_csv(Path(directory) / f'{split}.csv')
    if not rows or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('目标清单为空或 ID 重复')
    return rows


def author_splits(directory):
    sets = {}
    for split, reference, count in (('refit', 'train', 2472), ('test', 'test', 1649)):
        rows = read_split(directory, split)
        content = io.StringIO(newline='')
        writer = csv.writer(content, lineterminator='\r\n')
        writer.writerow(['svi_relative_path', 'label'])
        for row in rows:
            label = CLASS_NAMES[int(row['label'])]
            relative = f"{label}/{row['sample_id']}.png"
            if row['ground'] != f'00_SVI/{relative}' or row['satellite'] != f'01_Satellite/{relative}':
                raise ValueError('图像配对或标签与原复现不一致')
            writer.writerow([relative, label])
        digest = hashlib.sha256(content.getvalue().encode('utf-8')).hexdigest()
        if len(rows) != count or digest != EST_REFERENCE_SHA256[reference]:
            raise ValueError(f'{split} 目标、标签或顺序与原复现不一致')
        sets[split] = rows
    if {row['sample_id'] for row in sets['refit']} & {row['sample_id'] for row in sets['test']}:
        raise ValueError('训练与留出目标重复')
    return sets['refit'], sets['test']


def make_dataset(rows, settings, variant, condition='paired', condition_seed=42):
    names = modalities(variant)
    tiled = settings['architecture_version'] == 'est_patch_gate'
    if tiled and variant != 'full':
        raise ValueError('切片模型需要双视角数据')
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
                image = tf.cast(tf.io.decode_png(tf.io.read_file(paths[name]), channels=3), tf.float32)
            if name == 'satellite' and tiled:
                from patch_model import satellite_views
                image, patches = satellite_views(image, shape[:2])
                result['satellite_patches'] = patches
            else:
                image = tf.image.resize(image, shape[:2])
            result[name] = image
        return result, label

    # 沿用原复现的固定遍历顺序及 decode/resize，不增加训练增强。
    data = tf.data.Dataset.from_tensor_slices((paths, labels, ids))
    options = tf.data.Options()
    options.experimental_deterministic = True
    options.threading.private_threadpool_size = 4
    return data.map(decode, num_parallel_calls=4).batch(settings['batch_size']).with_options(options).prefetch(1)
