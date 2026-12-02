import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.input.read_text(encoding="utf-8"))
    saved = np.load(args.scores, allow_pickle=False)
    lookup = {int(value): index for index, value in enumerate(saved["ids"])}
    baseline_differences = {"global": [], "local": []}
    output = {"job_id": result["job_id"], "queries": result["queries"], "groups": {}}
    original_run = json.loads((args.scores.parent / "run.json").read_text(encoding="utf-8"))
    assert result["manifest"] == original_run["split_manifest"]
    output["split_manifest_verified"] = True
    for name in ["all", "both_correct", "repaired", "harmed", "both_wrong"]:
        records = [record for record in result["records"] if name == "all" or record["group"] == name]
        base_correct = joint_correct = joint_changed = average_correct = 0
        original_angle_best = 0
        angle_margins = []
        base_margins = []
        for record in records:
            candidates = np.asarray(record["candidates"])
            joint = [entry for entry in record["measurements"] if entry["mode"] == "joint"]
            single = [entry for entry in record["measurements"] if entry["mode"] == "ground_only"]
            assert [entry["rotation"] for entry in joint] == [0, 1, 2, 3]
            assert [entry["rotation"] for entry in single] == [0, 1, 2, 3]
            matrix = np.asarray([[value["fusion"] for value in entry["scores"]] for entry in joint])
            winners = candidates[matrix.argmax(1)]
            base_correct += winners[0] == record["id"]
            joint_correct += int((winners[1:] == record["id"]).sum())
            joint_changed += int((winners[1:] != winners[0]).sum())
            average_correct += candidates[matrix.mean(0).argmax()] == record["id"]
            true_position = record["candidates"].index(record["id"])
            true_angle_scores = np.asarray([entry["scores"][true_position]["local"] for entry in single])
            original_angle_best += int(true_angle_scores.argmax() == 0)
            angle_margins.append(float(true_angle_scores[0] - true_angle_scores[1:].mean()))
            base_margins.append(float(matrix[0, true_position] - np.delete(matrix[0], true_position).max()))
            if name == "all":
                row = lookup[record["id"]]
                for position, candidate in enumerate(candidates):
                    saved_position = np.flatnonzero(saved["candidate_ids"][row] == candidate)
                    if len(saved_position):
                        for key in baseline_differences:
                            baseline_differences[key].append(abs(joint[0]["scores"][position][key]
                                                                - float(saved[key + "_scores"][row, saved_position[0]])))
        output["groups"][name] = {
            "queries": len(records), "base_correct": int(base_correct),
            "joint_rotated_correct": int(joint_correct), "joint_rotated_total": len(records) * 3,
            "joint_winner_changes": int(joint_changed), "four_rotation_average_correct": int(average_correct),
            "true_pair_original_angle_highest_local": int(original_angle_best),
            "original_vs_other_angles_mean_local_margin": float(np.mean(angle_margins)),
            "base_mean_fusion_margin": float(np.mean(base_margins)),
        }
    # 分别检查全局、局部与融合，区分旋转对不同评分来源的影响。
    output["branches"] = {}
    for branch in ["global", "local", "fusion"]:
        counts = np.zeros(4, dtype=int)
        average_count = 0
        for record in result["records"]:
            entries = [entry for entry in record["measurements"] if entry["mode"] == "joint"]
            matrix = np.asarray([[value[branch] for value in entry["scores"]] for entry in entries])
            candidates = np.asarray(record["candidates"])
            counts += candidates[matrix.argmax(1)] == record["id"]
            average_count += candidates[matrix.mean(0).argmax()] == record["id"]
        output["branches"][branch] = {"correct_per_rotation": counts.tolist(),
                                        "four_rotation_average_correct": int(average_count)}
    hybrid_correct = 0
    for record in result["records"]:
        entries = [entry for entry in record["measurements"] if entry["mode"] == "joint"]
        fixed_global = np.asarray([value["global"] for value in entries[0]["scores"]])
        average_local = np.asarray([[value["local"] for value in entry["scores"]] for entry in entries]).mean(0)
        winner = record["candidates"][int((0.6 * fixed_global + 0.4 * average_local).argmax())]
        hybrid_correct += winner == record["id"]
    output["fixed_global_average_local_correct"] = int(hybrid_correct)
    output["baseline_max_absolute_difference"] = {key: float(max(values)) for key, values in baseline_differences.items()}
    output["interpretation"] = "有限候选和分组抽样诊断；方向分数最高次数不作为已训练方向分类器的 accuracy。"
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
