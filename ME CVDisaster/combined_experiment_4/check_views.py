import argparse
import json
from pathlib import Path

import numpy as np

from compare import folds


def verify(directory, baseline):
    report = json.loads((directory/"report.json").read_text())
    with np.load(directory/"predictions.npz") as rows, np.load(baseline/"predictions.npz") as reference:
        for k in ("ids", "sequence", "y", "fold", "geo", "est"):
            np.testing.assert_array_equal(rows[k], reference[k])
        y, geo = rows["y"], rows["geo"]
        assert len(set(rows["ids"])) == 384 and len(set(rows["sequence"])) == 97
        np.testing.assert_array_equal(folds(rows["sequence"]), rows["fold"])
        assert geo.sum() == report["geo"] == 70
        for name in ("est", "aligned", "crop", "small"):
            pred = rows[name]
            assert set(pred) <= {0, 1, 2}
            ok = pred == y
            stats = report["variants"][name]
            assert int(ok.sum()) == stats["correct"]
            assert int((geo & ok).sum()) == stats["joint"]
            assert stats["class_correct"] == np.bincount(y[ok], minlength=3).tolist()
            if name != "est":
                delta = report["changes"][name]
                base = rows[delta["reference"]] == y
                assert delta["paired"] == ok.sum()-base.sum()
                assert delta["joint"] == (geo & ok).sum()-(geo & base).sum()
                print(name, "joint gains/losses", int((geo & ok & ~base).sum()), int((geo & ~ok & base).sum()))
    print("VIEWS_OK", directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).parent/"results/cpu-5354983")
    verify(**vars(parser.parse_args()))
