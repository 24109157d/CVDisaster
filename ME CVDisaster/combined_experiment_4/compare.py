import argparse
import json
from pathlib import Path

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def folds(sequence):
    # 每条采集序列完整分配给同一个验证子集。
    names, indices, counts = np.unique(sequence, return_inverse=True, return_counts=True)
    sizes = np.zeros(5, dtype=int)
    assignment = np.zeros(len(names), dtype=int)
    for i in np.argsort(-counts, kind="stable"):
        assignment[i] = sizes.argmin()
        sizes[assignment[i]] += counts[i]
    return assignment[indices]


def interval(difference, groups):
    _, inverse = np.unique(groups, return_inverse=True)
    totals = np.bincount(inverse, weights=difference)
    counts = np.bincount(inverse)
    idx = np.random.default_rng(42).integers(len(counts), size=(5000, len(counts)))
    samples = totals[idx].sum(1)/counts[idx].sum(1)
    return np.round(np.percentile(samples, [2.5, 97.5])*100, 3).tolist()


def compare(data):
    ids, y, seq = [data[k] for k in ("ids", "y", "sequence")]
    n = len(y)
    assert n == len(np.unique(ids)) == 384 and set(y) == {0, 1, 2}
    fold = folds(seq)
    scores = data["geo_g"] @ data["geo_s"].T
    top = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    rows = np.arange(n)
    geo = top[:, 0] == rows
    base = ["est_g", "est_s", "center"]
    combinations = dict(est=base, ground=base+["geo_g"], satellite=base+["geo_s"],
                        global_pair=base+["geo_g", "geo_s"], matched=base+["matched"],
                        uniform=base+["uniform"], global_matched=base+["geo_g", "geo_s", "matched"])
    if "aligned" in data:
        combinations = dict(est=base, **{name: [name, *base[1:]] for name in ("aligned", "crop", "small")})
    prediction = {k: np.full(n, -1) for k in combinations}
    semantic = np.empty((n, 5))
    for f in range(5):
        test = fold == f
        train = ~test
        assert not set(seq[train]).intersection(seq[test])
        feature = {k: unit(data[k]-data[k][train].mean(0)) for k in set(sum(combinations.values(), []))}
        target = np.eye(3)[y[train]]
        mean = target.mean(0)
        for name, columns in combinations.items():
            x = np.concatenate([feature[k] for k in columns], axis=1)/np.sqrt(len(columns))
            # 相同正则强度的多分类岭回归，训练均值仅使用本折训练样本。
            kernel = x[train] @ x[train].T
            weights = np.linalg.solve(kernel+np.eye(len(kernel)), target-mean)
            logits = x[test] @ x[train].T @ weights + mean
            prediction[name][test] = logits.argmax(1)
        sat = unit(feature["est_s"]+feature["center"])
        semantic[test] = (feature["est_g"][test, None]*sat[top[test]]).sum(2)
    reference = prediction["est"] == y
    report = dict(n=n, sequences=len(set(seq)), classes=np.bincount(y).tolist(),
                  folds=np.bincount(fold).tolist(), geo=int(geo.sum()),
                  converged=int(data["diagnostics"][:, 3].sum()), variants={})
    for name, pred in prediction.items():
        assert (pred >= 0).all()
        ok = pred == y
        delta = ok.astype(int)-reference
        report["variants"][name] = dict(correct=int(ok.sum()), joint=int((geo & ok).sum()),
            gains=int((delta > 0).sum()), losses=int((delta < 0).sum()),
            class_correct=np.bincount(y[ok], minlength=3).tolist(),
            fold_delta=[int(delta[fold == f].sum()) for f in range(5)],
            paired_ci_pp=interval(delta, seq), joint_ci_pp=interval(delta*geo, seq))
    # 使用真实候选的 EST 视觉相似度作为离线诊断，不能用于单张图协议的正式推理。
    first = np.take_along_axis(scores, top, axis=1)
    best = top[rows, (first+.05*semantic).argmax(1)] == rows
    report["reverse"] = dict(gained=int((best & ~geo).sum()), lost=int((geo & ~best).sum()),
                             joint=int((best & reference).sum()), top5=int((top == rows[:, None]).sum()))
    return report, dict(ids=ids, y=y, sequence=seq, fold=fold, geo=geo, reverse=best, **prediction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("output", type=Path)
    parser.add_argument("--views")
    args = parser.parse_args()
    shards = []
    for i in range(4):
        with np.load(f"{args.prefix}-{i}.npz", allow_pickle=False) as archive:
            shards.append(dict(archive))
        if args.views:
            with np.load(f"{args.views}-{i}.npz", allow_pickle=False) as views:
                for key in ("ids", "sequence", "y"):
                    np.testing.assert_array_equal(views[key], shards[i][key])
                for key in ("aligned", "crop", "small"):
                    assert views[key].shape == shards[i]["est_g"].shape and np.isfinite(views[key]).all()
                    shards[i][key] = views[key]
    data = {k: np.concatenate([shard[k] for shard in shards]) for k in shards[0]}
    order = np.argsort(data["ids"])
    report, predictions = compare({k: v[order] for k, v in data.items()})
    if args.views:
        report.pop("reverse")
        predictions.pop("reverse")
        report["changes"] = {}
        for first, second in (("est", "aligned"), ("aligned", "crop"), ("crop", "small")):
            diff = (predictions[second] == predictions["y"]).astype(int) - (predictions[first] == predictions["y"])
            joint = diff*predictions["geo"]
            report["changes"][second] = dict(reference=first, paired=int(diff.sum()), joint=int(joint.sum()),
                paired_ci_pp=interval(diff, predictions["sequence"]), joint_ci_pp=interval(joint, predictions["sequence"]))
    args.output.mkdir()
    np.savez_compressed(args.output/"predictions.npz", **predictions)
    (args.output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)
