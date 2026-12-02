import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = np.load(args.scores, allow_pickle=False)
    ids = data["ids"]
    candidates = data["candidate_ids"]
    ground = data["global_scores"].astype(np.float64)
    local = data["local_scores"].astype(np.float64)
    matches = candidates == ids[:, None]
    valid = matches.any(1)
    correct = matches.argmax(1)
    rows = np.arange(len(ids))
    assert np.isfinite(ground).all() and np.isfinite(local).all()
    assert (matches.sum(1) <= 1).all()

    # 核验保存的 FP32 排名；集合外继续使用原全局排名。
    fused = np.float32(0.6) * data["global_scores"] + np.float32(0.4) * data["local_scores"]
    ranks = (fused > fused[rows, correct, None]).sum(1)
    ranks[~valid] = data["global_ranks"][~valid]
    assert np.array_equal(ranks, data["ranks"])

    # 求每个查询能够让正确候选成为第一名的全部凸组合权重区间。
    # 该计算读取正确标签，只用于描述现有分数的能力范围。
    intercept = ground[rows, correct, None] - ground
    slope = local[rows, correct, None] - local - intercept
    lower = np.zeros(len(ids))
    upper = np.ones(len(ids))
    possible = valid.copy()
    for column in range(candidates.shape[1]):
        a, b = intercept[:, column], slope[:, column]
        positive, negative = b > 0, b < 0
        lower[positive] = np.maximum(lower[positive], -a[positive] / b[positive])
        upper[negative] = np.minimum(upper[negative], -a[negative] / b[negative])
        possible &= ~((b == 0) & (a < 0))
    possible &= lower <= upper
    # 使用第三方线性规划求解器独立核验全部真实查询的区间判定。
    verified = np.zeros(len(ids), dtype=bool)
    for row in np.flatnonzero(valid):
        solved = linprog([0.0], A_ub=-slope[row, :, None], b_ub=intercept[row],
                         bounds=[(0.0, 1.0)], method="highs",
                         options={"primal_feasibility_tolerance": 1e-9})
        if solved.status not in (0, 2):
            raise RuntimeError(f"线性规划未完成: {solved.message}")
        verified[row] = solved.success
    assert np.array_equal(possible, verified)
    weights = (lower[possible] + upper[possible]) / 2
    checked = (1 - weights[:, None]) * ground[possible] + weights[:, None] * local[possible]
    assert (checked[rows[: len(checked)], correct[possible], None] >= checked - 1e-12).all()

    global_correct = data["global_ranks"] == 0
    local_ranks = (local > local[rows, correct, None]).sum(1)
    local_correct = valid & (local_ranks == 0)
    result = {
        "source_sha256": hashlib.sha256(args.scores.read_bytes()).hexdigest(),
        "queries": len(ids),
        "rank_reproduction": True,
        "linear_program_verification": True,
        "global_correct": int(global_correct.sum()),
        "fusion_correct": int((ranks == 0).sum()),
        "local_correct_in_global_top20": int(local_correct.sum()),
        "global_local_both_correct": int((global_correct & local_correct).sum()),
        "global_only_correct": int((global_correct & ~local_correct).sum()),
        "local_only_correct": int((~global_correct & local_correct).sum()),
        "both_wrong": int((~global_correct & ~local_correct).sum()),
        "rank_counts": {str(k): int((ranks < k).sum()) for k in [1, 2, 3, 5, 10, 20]},
        "top20_missing": int((~valid).sum()),
        "label_informed_weight_upper_bound": int(possible.sum()),
        "current_errors_recoverable_by_weight": int((possible & (ranks > 0)).sum()),
        "current_errors_unrecoverable_by_weight": int((~possible & (ranks > 0)).sum()),
        "interpretation": "标签参与计算的理论范围，不作为可部署方法或新模型成绩。",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
