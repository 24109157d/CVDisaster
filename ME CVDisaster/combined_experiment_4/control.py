import argparse
import json
from pathlib import Path

import numpy as np

from compare import unit


def control(prefix, output):
    # 固定每折训练样本的权重分布，只置换权重与查询的对应关系。
    rng = np.random.default_rng(42)
    with np.load(output/"predictions.npz") as z:
        ids, labels, fold, geo = [z[k] for k in ("ids", "y", "fold", "geo")]
    with np.load(output/"transfer.npz") as z:
        actual = z["soft"]
    shards = []
    for i in range(4):
        with np.load(f"{prefix}-{i}.npz") as z:
            shards.append(dict(z))
    order = np.argsort(np.concatenate([s["ids"] for s in shards]))
    x = {k: np.concatenate([s[k] for s in shards])[order] for k in shards[0]}
    np.testing.assert_array_equal(ids, x["ids"])
    estimates = np.empty((201, len(ids)), dtype=int)
    scores = x["geo_g"] @ x["geo_s"].T
    for i in range(5):
        fit, test = fold != i, fold == i
        train = scores[np.ix_(fit, fit)]
        rank = np.argsort(-train, axis=1, kind="stable")[:, :5]
        values = np.take_along_axis(train, rank, 1)
        prob = np.exp((values-values[:, :1])/.05)
        pos = rank == np.arange(len(train))[:, None]
        raw = 1+((prob/prob.sum(1, keepdims=True))*pos).sum(1)
        features = np.concatenate([unit(x[k]-x[k][fit].mean(0))
                                   for k in ("est_g", "est_s", "center")], 1)/np.sqrt(3.)
        kernel = features[fit] @ features[fit].T
        query = features[test] @ features[fit].T
        t = np.eye(3)[labels[fit]]
        for j in range(len(estimates)):
            w = raw if j == 0 else rng.permutation(raw)
            mu = np.average(t, axis=0, weights=w/w.mean())
            coef = np.linalg.solve(kernel+np.diag(w.mean()/w), t-mu)
            estimates[j, test] = (query @ coef+mu).argmax(1)
    np.testing.assert_array_equal(estimates[0], actual)
    paired = estimates == labels
    summary = {}
    for key, correct in (("paired", paired), ("joint", paired & geo)):
        n = correct.sum(1)
        summary[key] = dict(actual=int(n[0]), permutations=len(n)-1, mean=float(n[1:].mean()),
                            at_least_actual=int((n[1:] >= n[0]).sum()), counts=n[1:].tolist())
        print(key, n[0], n[1:].mean(), summary[key]["at_least_actual"])
    (output/"control.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    control(args.prefix, args.output)
