import csv
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import sys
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
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    if not replace:
        with path.open('x', encoding='utf-8') as handle:
            handle.write(payload)
        return
    temporary = path.with_name(f'.{path.name}-{uuid.uuid4().hex}')
    with temporary.open('x', encoding='utf-8') as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        raise ValueError('CSV 记录不能为空')
    with Path(path).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def new_directory(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def configuration(path=ROOT / 'config.json'):
    value = read_json(path)
    if value['architecture_version'] != 'multiscale_satread_v3':
        raise ValueError('当前代码要求 multiscale_satread_v3 配置')
    if value['training_objective_version'] != 'multiscale_protection_v3':
        raise ValueError('训练目标版本不一致')
    objective_values = [*value['class_weights'], value['lambda_protection'],
                        value['protection_tolerance'], value['kernel_l2'], value['brightness_delta'],
                        value['contrast_lower'], value['contrast_upper']]
    if not all(isinstance(item, (int, float)) and math.isfinite(item) for item in objective_values):
        raise ValueError('训练目标参数必须为有限数值')
    if (len(value['class_weights']) != 3 or min(value['class_weights']) <= 0
            or min(value['lambda_protection'], value['kernel_l2']) < 0
            or not 0 <= value['protection_tolerance'] < 1
            or not 0 <= value['brightness_delta'] <= 1
            or not 0 < value['contrast_lower'] <= 1 <= value['contrast_upper']):
        raise ValueError('类别权重、保护约束或增强参数无效')
    if value['precision_policy'] not in ('float32', 'mixed_float16') or value['loss_scale'] <= 0:
        raise ValueError('计算精度或 loss scale 配置无效')
    if (not 0 < value['ground_gradient_multiplier'] <= 1
            or not 0 < value['satellite_gradient_multiplier'] <= 1 or value['residual_logit_limit'] <= 0):
        raise ValueError('编码器梯度比例或分类修正范围无效')
    if value['seed'] != 626:
        raise ValueError('当前 EST 实验的训练种子必须为 626')
    if (value['split_protocol'] != 'est626' or value['split_seed'] != 626
            or value['train_ratio'] != 0.6 or value['validation_seed'] != 626
            or value['validation_fraction'] != 0.2):
        raise ValueError('当前实验要求 EST seed=626 的 6:4 划分及 seed=626 的内部验证划分')
    if value['epochs'] != 200 or value['batch_size'] != 12:
        raise ValueError('正式比较要求 200 epochs 和有效 batch size 12')
    if value['microbatch_per_replica'] not in (1, 2, 3, 6) or value['data_parallel_calls'] < 1:
        raise ValueError('每张 GPU 的 microbatch 或数据读取线程配置无效')
    if not 1 <= value['early_stopping_patience'] < value['epochs']:
        raise ValueError('验证停止条件需要正数 patience，并小于训练轮次上限')
    if (value['dimension'] <= 0 or value['heads'] <= 0 or value['attention_dimension'] <= 0
            or value['attention_dimension'] % value['heads'] or value['stage_dimension'] < 2):
        raise ValueError('特征维度或 attention heads 无效')
    if not math.isfinite(value['lambda_satellite']) or value['lambda_satellite'] <= 0:
        raise ValueError('独立卫星监督权重必须为有限正数')
    if min(value['lambda_base'], value['lambda_context'], value['lambda_ordinal']) < 0:
        raise ValueError('辅助监督权重不能小于零')
    if value['ground_shape'] != [512, 1024, 3] or value['satellite_shape'] != [512, 512, 3]:
        raise ValueError('当前实验要求街景 512×1024 和卫星 512×512')
    if any(value[key] not in (1, 2, 3, 4) for key in ('ground_trainable_from_stage', 'satellite_trainable_from_stage')):
        raise ValueError('编码器训练阶段必须位于 1 到 4')
    if not 0 <= value['gate_start_epoch'] < value['gate_full_epoch'] < value['epochs']:
        raise ValueError('门控预热轮次无效')
    if len(value['ordinal_boundary_weights']) != 2 or min(value['ordinal_boundary_weights']) <= 0:
        raise ValueError('有序损失需要两个正数分界权重')
    return value


@lru_cache(maxsize=32768)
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


def environment(argv=None):
    commit = os.environ['CVDISASTER_COMMIT']
    if re.fullmatch('[0-9a-f]{40}', commit) is None:
        raise ValueError('作业源码需要明确的完整 Git 提交号')
    return {
        'python': sys.version, 'platform': platform.platform(), 'argv': sys.argv if argv is None else argv,
        'commit': commit,
        'job_id': os.environ.get('SLURM_JOB_ID'),
        'source_sha256': source_fingerprints(),
        'packages': {item.metadata['Name']: item.version for item in importlib.metadata.distributions()},
    }


def source_fingerprints():
    return {path.name: sha256(path) for path in sorted(ROOT.glob('*.py'))}


def model_fingerprints():
    return {name: sha256(ROOT / name) for name in ('models.py', 'dataset.py', 'conditions.py', 'training.py', 'common.py')}


def require_compute_node():
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURMD_NODENAME'):
        raise RuntimeError('正式训练与评价需要 Slurm 计算节点')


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
