import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pyproj import CRS, Geod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.metadata.read_text(encoding="utf-8"))
    assert CRS.from_user_input(data["crs"]["properties"]["name"]).equals(CRS.from_user_input("OGC:CRS84"))
    features = data["features"]
    assert all(feature["geometry"]["type"] == "Point" for feature in features)
    lookup = {int(feature["properties"]["id"]): feature for feature in features}
    assert len(lookup) == len(features)
    scores = np.load(args.scores, allow_pickle=False)
    ids = scores["ids"]
    candidates = scores["candidate_ids"]
    values = np.float32(0.6) * scores["global_scores"] + np.float32(0.4) * scores["local_scores"]
    assert ((values == values.max(1, keepdims=True)).sum(1) == 1).all()
    winners = candidates[np.arange(len(ids)), values.argmax(1)]
    geod = Geod(ellps="WGS84")
    query_coordinates = np.asarray([lookup[int(value)]["geometry"]["coordinates"] for value in ids])
    winner_coordinates = np.asarray([lookup[int(value)]["geometry"]["coordinates"] for value in winners])
    _, _, distances = geod.inv(query_coordinates[:, 0], query_coordinates[:, 1],
                               winner_coordinates[:, 0], winner_coordinates[:, 1])
    wrong = winners != ids
    assert int(wrong.sum()) == int((scores["ranks"] > 0).sum())
    same_sequence = np.asarray([lookup[int(a)]["properties"]["sequence_i"] == lookup[int(b)]["properties"]["sequence_i"]
                                for a, b in zip(ids, winners)])
    compass = np.asarray([feature["properties"]["compass_an"] for feature in features], dtype=float)
    assert np.isfinite(compass).all()
    result = {
        "metadata_sha256": hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
        "metadata_rows": len(features),
        "fields": sorted(features[0]["properties"]),
        "finite_compass_rows": int(np.isfinite(compass).sum()),
        "compass_range": [float(compass.min()), float(compass.max())],
        "panorama_rows": sum(feature["properties"]["is_pano"] == 1 for feature in features),
        "sequence_count": len({feature["properties"]["sequence_i"] for feature in features}),
        "wrong_queries": int(wrong.sum()),
        "wrong_winner_distance_m_quantiles": {str(q): float(np.quantile(distances[wrong], q)) for q in [0, 0.25, 0.5, 0.75, 1]},
        "wrong_winner_within_m": {str(limit): int((wrong & (distances <= limit)).sum()) for limit in [1, 5, 10, 25, 50, 100, 250]},
        "wrong_winner_same_sequence": int((wrong & same_sequence).sum()),
        "interpretation": "距离描述图片 ID 对应的采集位置，不证明卫星覆盖范围或两个图片标签可以合并。",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
