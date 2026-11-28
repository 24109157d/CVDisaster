import argparse
from pathlib import Path

from common import check_manifest_settings, configuration, load_manifest, read_csv, sha256, write_json


def cases_from_manifest(manifest, data_root, weights):
    check_manifest_settings(configuration(), load_manifest(manifest))
    rows = read_csv(Path(manifest) / 'train.csv')
    chosen = []
    for label in ('0', '1', '2'):
        candidates = [item for item in rows if item['label'] == label]
        if not candidates:
            raise ValueError('当前训练集合中缺少对应类别')
        chosen.append(candidates[0])
    return {'data_root': str(data_root), 'weights': str(weights), 'targets': chosen,
            'manifest': str(Path(manifest).resolve()), 'manifest_sha256': sha256(Path(manifest) / 'manifest.json')}


def main():
    parser = argparse.ArgumentParser(description='从真实训练清单选择模型验证图片')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, cases_from_manifest(args.manifest, args.data_root, args.weights))


if __name__ == '__main__':
    main()
