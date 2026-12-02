import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from pyproj import Geod
from sklearn.model_selection import GroupShuffleSplit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    lookup = {int(item["properties"]["id"]): item for item in metadata["features"]}
    frame = pd.read_csv(args.train_split, header=None, names=["satellite", "ground"])
    ids = np.asarray([int(PurePosixPath(path).stem) for path in frame.satellite])
    assert np.array_equal(ids, [int(PurePosixPath(path).stem) for path in frame.ground])
    assert len(np.unique(ids)) == len(ids)
    groups = np.asarray([lookup[int(value)]["properties"]["sequence_i"] for value in ids])
    coords = np.asarray([lookup[int(value)]["geometry"]["coordinates"] for value in ids])
    train, validation = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(ids, groups=groups))
    assert not set(groups[train]) & set(groups[validation])
    geod = Geod(ellps="WGS84")
    first = np.repeat(coords[train], len(validation), axis=0)
    second = np.tile(coords[validation], (len(train), 1))
    _, _, distance = geod.inv(first[:, 0], first[:, 1], second[:, 0], second[:, 1])
    nearest = distance.reshape(len(train), len(validation)).min(1)
    kept = train[nearest > 25]
    assert len(kept) > 0
    result = {"train_split_sha256": hashlib.sha256(args.train_split.read_bytes()).hexdigest(),
              "seed": 42, "group_key": "sequence_i", "validation_group_fraction": 0.2,
              "source_training_pairs": len(ids), "source_training_groups": len(set(groups)),
              "initial_internal_training_pairs": len(train), "validation_pairs": len(validation),
              "validation_groups": len(set(groups[validation])),
              "excluded_within_25m": int((nearest <= 25).sum()), "internal_training_pairs": len(kept),
              "minimum_retained_distance_m": float(nearest[nearest > 25].min()),
              "training_ids": ids[kept].tolist(), "validation_ids": ids[validation].tolist(),
              "excluded_ids": ids[train[nearest <= 25]].tolist()}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if not key.endswith("_ids")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
