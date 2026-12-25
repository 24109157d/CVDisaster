import argparse
import json
from pathlib import Path
import sys

import numpy as np

from compare import folds, interval
from extract import sample


def verify(data, output):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"combined_experiment_3"))
    ids, train, sequence = sample(data)
    ids = sorted(ids)
    metrics = json.loads((output/"report.json").read_text())
    with np.load(output/"predictions.npz", allow_pickle=False) as archive:
        predictions = dict(archive)
    labels = np.array([train[i] for i in ids])
    groups = np.array([sequence[i] for i in ids])
    np.testing.assert_array_equal(predictions["ids"], ids)
    np.testing.assert_array_equal(predictions["sequence"], groups)
    np.testing.assert_array_equal(predictions["y"], labels)
    np.testing.assert_array_equal(predictions["fold"], folds(groups))
    geo = predictions["geo"]
    reference = predictions["est"] == labels
    assert metrics["geo"] == int(geo.sum())
    assert metrics["n"] == len(ids) and metrics["sequences"] == len(set(groups))
    assert set(metrics["variants"]) == {"est", "ground", "satellite", "global_pair",
                                        "matched", "uniform", "global_matched"}
    for name, result in metrics["variants"].items():
        successes = predictions[name] == labels
        assert np.isin(predictions[name], [0, 1, 2]).all()
        assert int(successes.sum()) == result["correct"]
        assert int((successes & geo).sum()) == result["joint"]
        assert int((successes & ~reference).sum()) == result["gains"]
        assert int((reference & ~successes).sum()) == result["losses"]
        delta = successes.astype(int)-reference
        assert result["joint_ci_pp"] == interval(delta*geo, groups)
        assert result["paired_ci_pp"] == interval(delta, groups)
        assert result["fold_delta"] == [int(delta[predictions["fold"] == f].sum()) for f in range(5)]
        print(name, result["correct"], result["joint"], result["joint_ci_pp"])
    reverse = predictions["reverse"]
    assert int((reverse & reference).sum()) == metrics["reverse"]["joint"]
    assert int((reverse & ~geo).sum()) == metrics["reverse"]["gained"]
    assert int((geo & ~reverse).sum()) == metrics["reverse"]["lost"]
    extra = json.loads((output/"transfer.json").read_text())
    with np.load(output/"transfer.npz", allow_pickle=False) as arrays:
        transfer = dict(arrays)
    np.testing.assert_array_equal(ids, transfer["ids"])
    np.testing.assert_array_equal(transfer["est"], predictions["est"])
    np.testing.assert_array_equal(transfer["geo"] == ids, geo)
    for name, cls, rank in [("base", "est", "geo"), ("soft", "soft", "geo"), ("hit", "hit", "geo"),
                            ("geo_query", "est", "geo_g"), ("est_query", "est", "est_g")]:
        record = extra[name]
        assert np.isin(transfer[rank], ids).all()
        assert np.isin(transfer[cls], [0, 1, 2]).all()
        hit = transfer[rank] == ids
        correct = transfer[cls] == labels
        joint = hit & correct
        change = joint.astype(int)-(geo & reference)
        assert int(hit.sum()) == record["geo"]
        assert int(correct.sum()) == record["paired"]
        assert int(joint.sum()) == record["joint"]
        assert int((change > 0).sum()) == record["gains"]
        assert int((change < 0).sum()) == record["losses"]
        assert interval(change, groups) == record["ci_pp"]
        assert record["by_class"] == np.bincount(labels[joint], minlength=3).tolist()
        assert record["fold_delta"] == [int(change[predictions["fold"] == i].sum()) for i in range(5)]
        print(name, record["paired"], record["joint"], record["ci_pp"])
    print("VERIFIED", len(ids), len(set(groups)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.data, args.output)
