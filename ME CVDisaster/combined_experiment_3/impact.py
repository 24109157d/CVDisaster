import argparse
import csv
import json
import random
from pathlib import Path

from benchmark import evaluate, load_predictions, manifest


SEEDS = range(42, 52)


def assignment(ids, seed):
    order = sorted(ids)
    if len(order) < 2:
        raise ValueError("错配至少需要两张图片")
    random.Random(seed).shuffle(order)
    return dict(zip(order, order[-1:] + order[:-1]))


def indexed(truth, rows):
    rows = list(rows)
    evaluate(truth, rows)
    return {q: (s, y) for q, s, y in rows}


def impact(truth, retrieved, paired, shuffled=None):
    actual = indexed(truth, retrieved)
    oracle = indexed(truth, paired)
    counts = dict.fromkeys(("corrected", "harmed", "both_correct", "wrong_same", "wrong_changed"), 0)
    for q, (sat, pred) in actual.items():
        reference, corrected = oracle[q]
        if reference != q or (sat == q and pred != corrected):
            raise ValueError(f"真实配对或同图预测不一致 {q}")
        if sat == q:
            continue
        if pred == truth[q]:
            key = "both_correct" if corrected == pred else "harmed"
        elif corrected == truth[q]:
            key = "corrected"
        else:
            key = "wrong_same" if corrected == pred else "wrong_changed"
        counts[key] += 1
    m = sum(counts.values())
    n = len(truth)
    plus, minus = counts["corrected"], counts["harmed"]
    report = dict(n=n, geo_errors=m, counts=counts,
                  correction_rate=plus/m if m else None,
                  harm_rate=minus/m if m else None,
                  change_rate=(plus+minus+counts["wrong_changed"])/m if m else None,
                  paired_minus_retrieved_pp=100*(plus-minus)/n,
                  retrieved_minus_shuffled_pp=None)
    if shuffled is None:
        return report
    if set(shuffled) != set(SEEDS):
        raise ValueError("错配种子必须为 42 至 51")
    net = joint_net = 0
    per_seed = {}
    for seed in SEEDS:
        expected = assignment(truth, seed)
        control = indexed(truth, shuffled[seed])
        delta = 0
        for q, (sat, pred) in actual.items():
            candidate, other = control[q]
            if candidate != expected[q] or (candidate == sat and other != pred):
                raise ValueError(f"错配名单或同图预测不一致 {seed} {q}")
            change = int(pred == truth[q]) - int(other == truth[q])
            delta += change
            joint_net += (q == sat) * change
        per_seed[seed] = 100 * delta / n
        net += delta
    report.update(retrieved_minus_shuffled_pp=100*net/(n*len(SEEDS)),
                  fixed_geo_joint_gain_pp=100*joint_net/(n*len(SEEDS)), gain_pp_by_seed=per_seed)
    return report


def from_directory(truth, directory):
    return impact(truth, load_predictions(directory / "retrieved.csv"),
                  load_predictions(directory / "paired.csv"),
                  {s: load_predictions(directory / f"shuffled_{s}.csv") for s in SEEDS})


def historical(truth, path):
    with path.open(encoding="utf8", newline="") as stream:
        rows = csv.DictReader(stream)
        field = "paired_prediction" if "paired_prediction" in rows.fieldnames else "paired_satellite_prediction"
        paired = [(int(r["sample_id"]), int(Path(r["true_satellite"]).stem), int(r[field])) for r in rows]
    return impact(truth, load_predictions(path), paired)


def compare(truth, baseline, proposed):
    left = indexed(truth, baseline)
    right = indexed(truth, proposed)
    a = {q for q, y in truth.items() if left[q] == (q, y)}
    b = {q for q, y in truth.items() if right[q] == (q, y)}
    return dict(n=len(truth), baseline_joint_accuracy=len(a)/len(truth),
                proposed_joint_accuracy=len(b)/len(truth), newly_correct=len(b-a),
                newly_incorrect=len(a-b), joint_gain_pp=100*(len(b)-len(a))/len(truth))


def shared_errors(truth, baseline, proposed):
    groups = {}
    common = set(truth)
    for name, directory in (("baseline", baseline), ("proposed", proposed)):
        actual = indexed(truth, load_predictions(directory / "retrieved.csv"))
        paired = indexed(truth, load_predictions(directory / "paired.csv"))
        common.intersection_update(q for q, (s, _) in actual.items() if q != s)
        groups[name] = actual, paired
    result = {"n": len(common)}
    for name, (actual, paired) in groups.items():
        changes = [(actual[q][1], paired[q][1], truth[q]) for q in common]
        m = len(changes)
        result[name] = dict(
            correction_rate=sum(r != y == p for r, p, y in changes)/m if m else None,
            harm_rate=sum(r == y != p for r, p, y in changes)/m if m else None,
            change_rate=sum(r != p for r, p, y in changes)/m if m else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("val", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.val.name != "val_60.csv":
        parser.error("正式比较要求 val_60.csv")
    truth = manifest(args.val)
    if args.source.is_dir():
        result = from_directory(truth, args.source)
        if args.baseline:
            result["baseline_impact"] = from_directory(truth, args.baseline)
            result["shared_geo_errors"] = shared_errors(truth, args.baseline, args.source)
            result["comparison"] = compare(truth, load_predictions(args.baseline / "retrieved.csv"),
                                           load_predictions(args.source / "retrieved.csv"))
    else:
        if args.baseline:
            parser.error("两组比较需要完整预测目录")
        result = historical(truth, args.source)
    print(json.dumps(result, indent=2))
