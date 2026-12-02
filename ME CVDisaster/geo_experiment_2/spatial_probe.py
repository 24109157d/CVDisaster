import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=4)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURMD_NODENAME"):
        raise RuntimeError("真实图片诊断必须在 Slurm 计算节点执行")
    torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    start = time.monotonic()
    root = args.repository.resolve()
    experiment = root / "ME CVDisaster" / "geo_experiment_1"
    sys.path.insert(0, str(experiment))
    from geolocalization.data import make_datasets
    from geolocalization.local_cache import StageRecorder
    from geolocalization.local_matching import LocalMatcher
    from sample4geo.model import TimmModel

    sha = digest(args.checkpoint)
    if sha != "23cf8789b0b04b5e564741972dcaf9c38eef46d16a3037db77c321a513d0bce1":
        raise ValueError("checkpoint SHA256 与实验一记录不一致")
    saved = torch.load(args.checkpoint, map_location="cpu")
    config = saved["config"]
    model = TimmModel("convnext_base.fb_in22k_ft_in1k_384", pretrained=False, img_size=384).eval()
    model.load_state_dict(saved["global"], strict=True)
    matcher = LocalMatcher(config).eval()
    matcher.load_state_dict(saved["local"], strict=True)
    for module in (model, matcher):
        module.requires_grad_(False)
    datasets, manifest, transforms = make_datasets(config, model.get_config())
    ground_set = datasets["test_ground"]
    satellite_set = datasets["test_satellite"]
    ground_lookup = {int(value): index for index, value in enumerate(ground_set.label)}
    satellite_lookup = {int(value): index for index, value in enumerate(satellite_set.label)}
    scores = np.load(experiment / "results/4316915/retrieval_scores.npz", allow_pickle=False)
    global_ok, fusion_ok = scores["global_ranks"] == 0, scores["ranks"] == 0
    masks = {
        "both_correct": global_ok & fusion_ok,
        "repaired": ~global_ok & fusion_ok,
        "harmed": global_ok & ~fusion_ok,
        "both_wrong": ~global_ok & ~fusion_ok,
    }
    rng = np.random.default_rng(42)
    selected = []
    groups = {}
    for name, mask in masks.items():
        chosen = rng.choice(np.flatnonzero(mask), args.per_group, replace=False)
        selected.extend(chosen.tolist())
        groups.update({int(row): name for row in chosen})
    query_ids = [int(scores["ids"][row]) for row in selected]
    candidate_lists = {}
    for row in selected:
        query_id = int(scores["ids"][row])
        candidate_lists[query_id] = list(dict.fromkeys([query_id] + scores["candidate_ids"][row, :2].tolist()))
    satellite_ids = sorted({value for values in candidate_lists.values() for value in values})
    cache = {}

    # 对实际输入图片进行变换后重新提取特征，保留与原 Dataset 相同的预处理。
    with torch.inference_mode():
        for view, ids, dataset, lookup in (
            ("ground", query_ids, ground_set, ground_lookup),
            ("satellite", satellite_ids, satellite_set, satellite_lookup),
        ):
            with StageRecorder(model, view) as recorder:
                for image_id in ids:
                    image, label = dataset[lookup[image_id]]
                    assert int(label) == image_id
                    for rotation in range(4):
                        transformed = (torch.roll(image, shifts=-(image.shape[2] // 4) * rotation, dims=2)
                                       if view == "ground" else torch.rot90(image, rotation, dims=(1, 2)))
                        raw, stages = recorder.forward(transformed.unsqueeze(0))
                        encoded = matcher.encode(*stages, view)
                        cache[(view, image_id, rotation)] = (F.normalize(raw.float(), dim=-1), encoded)
                    print(f"特征完成 {view} {image_id}", flush=True)

        def score_pair(query_id, candidate_id, ground_rotation, satellite_rotation):
            g_global, ground = cache[("ground", query_id, ground_rotation)]
            s_global, satellite = cache[("satellite", candidate_id, satellite_rotation)]
            local, statistics, diagnostics = matcher.score_pairs(ground, satellite)
            if not (diagnostics[:, 3] == 1).all():
                raise RuntimeError("部分匹配未达到收敛条件")
            global_score = float((g_global * s_global).sum())
            local_score = float(local[0])
            return {"global": global_score, "local": local_score,
                    "fusion": 0.6 * global_score + 0.4 * local_score,
                    "statistics": statistics[0].tolist()}

        records = []
        for row, query_id in zip(selected, query_ids):
            candidates = candidate_lists[query_id]
            measurements = []
            # 同步旋转保持相对方向；仅旋转街景改变跨视角相对方向。
            for mode in ("joint", "ground_only"):
                for rotation in range(4):
                    current = [score_pair(query_id, candidate, rotation, rotation if mode == "joint" else 0)
                               for candidate in candidates]
                    measurements.append({"mode": mode, "rotation": rotation, "scores": current,
                                         "winner": candidates[int(np.argmax([value["fusion"] for value in current]))]})
            records.append({"id": query_id, "group": groups[row], "candidates": candidates,
                            "global_rank": int(scores["global_ranks"][row]),
                            "fusion_rank": int(scores["ranks"][row]), "measurements": measurements})
            print(f"评分完成 {query_id}", flush=True)

    # 读取 GeoJSON 的公开属性名称及有效数量，检查方向标签的基础信息。
    metadata_path = Path(config["data_root"]) / "02_Position/CVIAN_position.geojson"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    properties = [feature["properties"] for feature in metadata["features"]]
    fields = sorted({key for item in properties for key in item})
    compass = [float(item["compass_an"]) for item in properties if item.get("compass_an") is not None]
    summary = {}
    for mode in ("joint", "ground_only"):
        baseline = []
        variants = []
        true_local_changes = []
        for record in records:
            entries = [item for item in record["measurements"] if item["mode"] == mode]
            baseline.append(entries[0]["winner"] == record["id"])
            variants.extend(item["winner"] == record["id"] for item in entries[1:])
            true_local_changes.extend(item["scores"][0]["local"] - entries[0]["scores"][0]["local"]
                                      for item in entries[1:])
        summary[mode] = {"base_correct": int(sum(baseline)), "rotated_correct": int(sum(variants)),
                         "rotated_total": len(variants),
                         "true_local_mean_change": float(np.mean(true_local_changes)),
                         "true_local_mean_absolute_change": float(np.mean(np.abs(true_local_changes)))}
    result = {"job_id": os.environ["SLURM_JOB_ID"], "node": socket.gethostname(),
              "checkpoint_sha256": sha, "torch": torch.__version__, "device": "cpu",
              "elapsed_seconds": time.monotonic() - start, "manifest": manifest,
              "metadata": {"fields": fields, "rows": len(properties), "compass_count": len(compass),
                           "compass_min": min(compass), "compass_max": max(compass)},
              "queries": len(records), "satellite_images": len(satellite_ids),
              "summary": summary, "records": records,
              "scope": "按既有错误类型均衡抽样，包含正确候选的有限候选集诊断，不代表完整图库 accuracy。"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
