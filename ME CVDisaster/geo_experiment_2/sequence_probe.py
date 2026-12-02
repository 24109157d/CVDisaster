import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from pyproj import Geod


def quantiles(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("统计输入为空或包含非有限值")
    return {str(q): float(np.quantile(values, q)) for q in [0, 0.25, 0.5, 0.75, 1]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    lookup = {int(item["properties"]["id"]): item for item in metadata["features"]}
    assert len(lookup) == len(metadata["features"])
    sequences = defaultdict(list)
    for image_id, feature in lookup.items():
        sequences[feature["properties"]["sequence_i"]].append(image_id)
    geod = Geod(ellps="WGS84")
    neighbour_pairs = set()
    time_gaps, distances = [], []
    duplicate_times = 0
    # 按已保留图片的采集时间排序；这些相邻记录不等同于原始视频的连续帧。
    for values in sequences.values():
        ordered = sorted(values, key=lambda value: (lookup[value]["properties"]["captured_a"], value))
        time_counts = Counter(lookup[value]["properties"]["captured_a"] for value in values)
        for first, second in zip(ordered, ordered[1:]):
            gap = (lookup[second]["properties"]["captured_a"] - lookup[first]["properties"]["captured_a"]) / 1000
            assert gap >= 0
            duplicate_times += gap == 0
            time_gaps.append(gap)
            a = lookup[first]["geometry"]["coordinates"]
            b = lookup[second]["geometry"]["coordinates"]
            distances.append(geod.inv(a[0], a[1], b[0], b[1])[2])
            if gap > 0 and time_counts[lookup[first]["properties"]["captured_a"]] == 1 and time_counts[lookup[second]["properties"]["captured_a"]] == 1:
                neighbour_pairs.add(frozenset((first, second)))

    scores = np.load(args.scores, allow_pickle=False)
    ids = scores["ids"]
    candidates = scores["candidate_ids"]
    fused = np.float32(0.6) * scores["global_scores"] + np.float32(0.4) * scores["local_scores"]
    assert ((fused == fused.max(1, keepdims=True)).sum(1) == 1).all()
    winners = candidates[np.arange(len(ids)), fused.argmax(1)]
    errors = []
    for first, second in zip(ids, winners):
        if first == second:
            continue
        first, second = int(first), int(second)
        a, b = lookup[first], lookup[second]
        coordinate_a, coordinate_b = a["geometry"]["coordinates"], b["geometry"]["coordinates"]
        distance = geod.inv(*coordinate_a, *coordinate_b)[2]
        errors.append({"id": first, "prediction": second, "distance_m": distance,
                       "same_sequence": a["properties"]["sequence_i"] == b["properties"]["sequence_i"],
                       "adjacent_retained_records": frozenset((first, second)) in neighbour_pairs})
    assert len(errors) == int((scores["ranks"] > 0).sum())

    frame = pd.read_csv(args.train_split, header=None, names=["satellite", "ground"])
    train_ids = {int(PurePosixPath(value).stem) for value in frame.satellite}
    test_ids = set(ids.tolist())
    assert not train_ids & test_ids
    assert train_ids | test_ids == set(lookup)
    train_sequences = {lookup[value]["properties"]["sequence_i"] for value in train_ids}
    test_sequences = {lookup[value]["properties"]["sequence_i"] for value in test_ids}
    result = {
        "metadata_sha256": hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
        "records": len(lookup), "sequences": len(sequences),
        "single_record_sequences": sum(len(values) == 1 for values in sequences.values()),
        "records_per_sequence": quantiles([len(values) for values in sequences.values()]),
        "adjacent_time_seconds": quantiles(time_gaps),
        "adjacent_distance_m": quantiles(distances), "adjacent_duplicate_timestamps": int(duplicate_times),
        "unique_time_adjacent_pairs": len(neighbour_pairs),
        "train_sequences": len(train_sequences), "test_sequences": len(test_sequences),
        "shared_train_test_sequences": len(train_sequences & test_sequences),
        "test_records_with_training_sequence": sum(lookup[value]["properties"]["sequence_i"] in train_sequences for value in test_ids),
        "errors": len(errors),
        "same_sequence_errors": sum(value["same_sequence"] for value in errors),
        "adjacent_retained_record_errors": sum(value["adjacent_retained_records"] for value in errors),
        "same_sequence_errors_within_25m": sum(value["same_sequence"] and value["distance_m"] <= 25 for value in errors),
        "different_sequence_errors_within_25m": sum(not value["same_sequence"] and value["distance_m"] <= 25 for value in errors),
        "scope": "时间相同的记录按 ID 排列用于描述距离；错误相邻关系只统计两端时间均唯一的相邻记录。未读取邻帧图片或训练序列模型。",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
