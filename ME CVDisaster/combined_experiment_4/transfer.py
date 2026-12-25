import argparse
import json
from pathlib import Path

import numpy as np

from compare import folds, interval, unit


def evaluate(data, baseline):
    ids, y, seq = [data[k] for k in ("ids", "y", "sequence")]
    np.testing.assert_array_equal(ids, baseline["ids"])
    fold = folds(seq)
    np.testing.assert_array_equal(fold, baseline["fold"])
    n = len(ids)
    rows = np.arange(n)
    scores = data["geo_g"] @ data["geo_s"].T
    top = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    b = np.take_along_axis(scores, top, axis=1)
    geo = top[:, 0] == rows
    np.testing.assert_array_equal(geo, baseline["geo"])
    estimates = {name: np.full(n, -1) for name in ("est", "soft", "hit")}
    selection = {"geo": top[:, 0]}
    for key in ("geo_g", "est_g"):
        selection[key] = np.full(n, -1)
    for i in range(5):
        fit, test = fold != i, fold == i
        # 训练权重只使用该折训练图库内的自然排名。
        train_scores = scores[np.ix_(fit, fit)]
        rank = np.argsort(-train_scores, axis=1, kind="stable")[:, :5]
        values = np.take_along_axis(train_scores, rank, axis=1)
        probability = np.exp((values-values[:, :1])/.05)
        positive = rank == np.arange(len(rank))[:, None]
        p = ((probability/probability.sum(1, keepdims=True))*positive).sum(1)
        weights = {"est": np.ones(len(rank)), "soft": 1+p, "hit": 1+positive[:, 0].astype(float)}
        x = {k: unit(data[k]-data[k][fit].mean(0))
             for k in ("est_g", "est_s", "center", "geo_g", "geo_s")}
        a = np.concatenate([x[k] for k in ("est_g", "est_s", "center")], 1)/np.sqrt(3.)
        k = a[fit] @ a[fit].T
        t = np.eye(3)[y[fit]]
        for name, w in weights.items():
            v = w/w.mean()
            mu = np.average(t, axis=0, weights=v)
            coef = np.linalg.solve(k+np.diag(1/v), t-mu)
            estimates[name][test] = (a[test] @ a[fit].T @ coef + mu).argmax(1)
        # 使用训练折真实配对拟合街景到 GEO 卫星特征的线性映射。
        for key in ("geo_g", "est_g"):
            source = x[key][fit]
            coef = np.linalg.solve(source @ source.T+np.eye(len(source)), x["geo_s"][fit])
            query = unit(x[key][test] @ source.T @ coef)
            alignment = np.sum(query[:, None]*x["geo_s"][top[test]], axis=2)
            choice = (b[test]+.05*alignment).argmax(1)
            selection[key][test] = top[test, choice]
    np.testing.assert_array_equal(estimates["est"], baseline["est"])
    ref = geo & (estimates["est"] == y)
    result = {}
    for name, key, variant in [("base", "geo", "est"), ("soft", "geo", "soft"),
                               ("hit", "geo", "hit"), ("geo_query", "geo_g", "est"),
                               ("est_query", "est_g", "est")]:
        g = selection[key] == rows
        t = estimates[variant] == y
        change = (g & t).astype(int)-ref
        result[name] = dict(geo=int(g.sum()), paired=int(t.sum()), joint=int((g & t).sum()),
                            gains=int((change > 0).sum()), losses=int((change < 0).sum()),
                            geo_gain=int((g & ~geo).sum()), geo_loss=int((geo & ~g).sum()),
                            by_class=np.bincount(y[g & t], minlength=3).tolist(),
                            fold_delta=[int(change[fold == i].sum()) for i in range(5)],
                            ci_pp=interval(change, seq))
    predictions = dict(ids=ids, **estimates, **{k: ids[v] for k, v in selection.items()})
    return result, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    blocks = []
    for i in range(4):
        with np.load(f"{args.prefix}-{i}.npz") as archive:
            blocks.append(dict(archive))
    data = {k: np.concatenate([x[k] for x in blocks]) for k in blocks[0]}
    order = np.argsort(data["ids"])
    with np.load(args.results/"predictions.npz") as baseline:
        report, outputs = evaluate({k: v[order] for k, v in data.items()}, baseline)
    with (args.results/"transfer.npz").open("xb") as stream:
        np.savez_compressed(stream, **outputs)
    (args.results/"transfer.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)
