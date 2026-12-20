import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for path in args.runs:
        runs.append({name: json.loads((path / f"{name}.json").read_text(encoding="utf-8"))
                     for name in ("run", "result", "history", "queries")})
    baseline = next(v for v in runs if v["result"]["variant"] == "A")
    results = []
    for run in runs:
        if run["result"]["checkpoint_selection"] != baseline["result"]["checkpoint_selection"]:
            raise ValueError("比较模型的 checkpoint 选择规则不一致")
        # 比较实际全局轨迹，不能只凭相同 seed 声称公平。
        for name in ("split_manifest", "initial_global_sha256", "transforms"):
            if run["run"][name] != baseline["run"][name]:
                raise ValueError(f"实验公共设置不一致: {name}")
        if len(run["history"]) != len(baseline["history"]):
            raise ValueError("训练轮次数不一致")
        for first, second in zip(run["history"], baseline["history"]):
            for name in ("sample_ids", "global_sha256", "global_step", "local_step"):
                if first[name] != second[name]:
                    raise ValueError(f"实际训练轨迹不一致: {name}")
        if run["queries"]["ids"] != baseline["queries"]["ids"]:
            raise ValueError("评价查询顺序不一致")
        before = [v == 0 for v in baseline["queries"]["ranks"]]
        after = [v == 0 for v in run["queries"]["ranks"]]
        results.append({"variant": run["result"]["variant"], "metrics": run["result"]["metrics"],
            "difference_pp": run["result"]["metrics"]["R@1"] - baseline["result"]["metrics"]["R@1"],
            "repaired_vs_A": sum(not a and b for a, b in zip(before, after)),
            "harmed_vs_A": sum(a and not b for a, b in zip(before, after)), "global_trajectory_equal": True})
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
