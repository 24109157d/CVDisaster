import csv
from pathlib import Path
import sys

from fit import check
from zoom import Zoom, Pairs


if __name__ == "__main__":
    source, manifest, weights, output = map(Path, sys.argv[1:])
    rows = []
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if all((source / row[name]).is_file() for name in ("ground", "satellite")):
                rows.append({**row, "ground": source / row["ground"], "satellite": source / row["satellite"]})
    if len(rows) < 2:
        raise ValueError("真实训练样本不足")
    output.mkdir(parents=True)
    check(Zoom(weights), Pairs(rows), output)
