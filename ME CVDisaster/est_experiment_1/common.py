import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import uuid


ROOT = Path(__file__).resolve().parent
CLASS_NAMES = ('0_MinorDamage', '1_ModerateDamage', '2_SevereDamage')
SPLIT_KEYS = ('split_protocol', 'split_seed', 'train_ratio', 'validation_seed', 'validation_fraction')
EST_REFERENCE_SHA256 = {
    'train': 'd4c8793214d2f99878232b54dfefa9c040c8d48e2c1f657ff38a4b457d5abb5a',
    'test': '516a07589b7f41a889a209a7b3852e4b81c0ae6cc290a410273f6ff1c504c41c'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value, replace=False):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    if not replace:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(text)
        return
    temporary = path.with_name(f'.{path.name}-{uuid.uuid4().hex}')
    with temporary.open('x', encoding='utf-8') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError('CSV 记录不能为空')
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def new_directory(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def configuration(path=ROOT / 'config.json'):
    value = read_json(path)
    expected = {'epochs': 200, 'batch_size': 12,
        'learning_rate': .01, 'warmup_learning_rate': .001, 'warmup_steps': 10,
        'ground_shape': [512, 1024, 3], 'satellite_shape': [512, 512, 3],
        'split_protocol': 'est626', 'split_seed': 626, 'train_ratio': .6,
        'validation_seed': 626, 'validation_fraction': .2}
    for key, required in expected.items():
        if value[key] != required:
            raise ValueError(f'原复现结构的配置不一致: {key}')
    architectures = {'est_concat_v1': ('gcvit_tiny', 'raw'),
                     'est_4490600_base': ('convnext_tiny', 'builtin_imagenet'),
                     'est_patch_gate': ('convnext_tiny', 'builtin_imagenet')}
    if architectures[value['architecture_version']] != (value['backbone'], value['preprocessing']):
        raise ValueError('编码器与输入处理不一致')
    if value.get('fusion_reader', 'joint') not in ('global', 'joint', 'none'):
        raise ValueError('卫星读取方式无效')
    if value['architecture_version'] == 'est_patch_gate' and value['patch_pooling'] not in ('gated', 'uniform'):
        raise ValueError('切片汇总方式无效')
    return value


def image_path(root, relative):
    relative = PurePosixPath(relative)
    root = Path(root).resolve()
    if (len(relative.parts) != 3 or relative.parts[0] not in ('00_SVI', '01_Satellite')
            or relative.parts[1] not in CLASS_NAMES or relative.suffix != '.png'
            or not relative.stem.isdecimal()):
        raise ValueError(f'图片路径无效: {relative}')
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or path.stat().st_size == 0:
        raise ValueError(f'图片文件无效: {path}')
    return str(path)


def load_manifest(directory):
    directory = Path(directory).resolve()
    metadata = read_json(directory / 'manifest.json')
    for name, digest in metadata['files'].items():
        path = directory / name
        if path.parent != directory or sha256(path) != digest:
            raise ValueError(f'固定清单指纹不一致: {name}')
    return metadata


def check_manifest_settings(settings, manifest):
    if (manifest['protocol'] != settings['split_protocol']
            or manifest['split_settings'] != {key: settings[key] for key in SPLIT_KEYS}
            or manifest['reference_splits_sha256'] != EST_REFERENCE_SHA256):
        raise ValueError('模型配置与复现 EST 的固定划分不一致')


def require_compute_node():
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURMD_NODENAME'):
        raise RuntimeError('正式训练与评价需要 Slurm 计算节点')


def model_fingerprints():
    return {name: sha256(ROOT / name) for name in
            ('models.py', 'restored.py', 'patch_model.py', 'dataset.py', 'training.py', 'common.py', 'train.py', 'evaluate.py')}
