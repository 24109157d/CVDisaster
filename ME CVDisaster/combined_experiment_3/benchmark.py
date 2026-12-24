import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "combined_experiment_1/results/4308780/predictions.csv"
CLASSES = ("0_MinorDamage", "1_ModerateDamage", "2_SevereDamage")
DIGEST = {
    "train_60.csv": "53286cb98749755f7e04d1b8b2b4a64a00331389ea75dff6d1a99b5d99378ccd",
    "val_60.csv": "f37b6f4e18f001d1b2e46be92fd819275ac6c45581ec3eca30adf7c08d88548d",
}


def manifest(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST[path.name]:
        raise ValueError(f"名单指纹不符 {path}")
    rows = {}
    with path.open(newline="", encoding="utf8") as stream:
        for satellite, aligned in csv.reader(stream):
            name = Path(satellite).relative_to("01_Satellite")
            key = int(name.stem)
            if name != Path(aligned).relative_to("00_SVI_aligned") or key in rows:
                raise ValueError(key)
            rows[key] = CLASSES.index(name.parent.name)
    return rows


def load_predictions(path):
    if path.suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf8"))
        return [(r["sample_id"], r["satellite_id"], r["damage"]) for r in rows]
    with path.open(newline="", encoding="utf8") as stream:
        rows = csv.DictReader(stream)
        if "retrieved_satellite" in rows.fieldnames:
            field = ("combined_prediction" if "combined_prediction" in rows.fieldnames
                     else "geo_retrieved_satellite_prediction")
            return [(int(r["sample_id"]), int(Path(r["retrieved_satellite"]).stem),
                     int(r[field])) for r in rows]
        return [(int(r["sample_id"]), int(r["satellite_id"]), int(r["damage"])) for r in rows]


def location_metrics(path, truth, predictions):
    features = json.loads(path.read_text(encoding="utf8"))["features"]
    positions = {}
    for entry in features:
        p = entry["properties"]
        key = int(p["id"])
        lat, lon = float(p["lat"]), float(p["lon"])
        if key in positions or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(key)
        positions[key] = math.radians(lat), math.radians(lon)
    errors = []
    hits = {25: 0, 50: 0, 100: 0}
    for query, candidate, damage in predictions:
        a, x = positions[query]
        b, y = positions[candidate]
        h = math.sin((a-b)/2)**2 + math.cos(a)*math.cos(b)*math.sin((x-y)/2)**2
        distance = 2 * 6371008.8 * math.asin(min(1., math.sqrt(h)))
        if query != candidate:
            errors.append(distance)
        for radius in hits:
            hits[radius] += int(distance <= radius and damage == truth[query])
    errors.sort()
    return dict(joint_within_m={radius: count / len(truth) for radius, count in hits.items()},
                wrong_median_m=statistics.median(errors) if errors else None,
                wrong_p90_m=errors[math.ceil(.9 * len(errors))-1] if errors else None)


def evaluate(truth, predictions, positions=None):
    predictions = list(predictions)
    seen = set()
    matrix = [[0] * 3 for _ in CLASSES]
    cells = dict.fromkeys(("G1E1", "G1E0", "G0E1", "G0E0"), 0)
    by_class = [dict(cells) for _ in CLASSES]
    for query, candidate, damage in predictions:
        if (any(type(x) is not int for x in (query, candidate, damage))
                or query in seen or query not in truth or candidate not in truth or damage not in range(3)):
            raise ValueError((query, candidate, damage))
        seen.add(query)
        label = truth[query]
        matrix[label][damage] += 1
        cell = f"G{int(candidate == query)}E{int(damage == label)}"
        cells[cell] += 1
        by_class[label][cell] += 1
    if not truth or seen != truth.keys():
        raise ValueError("查询名单不完整")
    n = len(seen)
    a, b, c, d = cells.values()
    f1 = []
    for k, row in enumerate(matrix):
        denominator = sum(row) + sum(r[k] for r in matrix)
        f1.append(2 * row[k] / denominator if denominator else 0.)
    support = [sum(row) for row in matrix]
    joint = [group["G1E1"] / count if count else None for group, count in zip(by_class, support)]
    predicted = [sum(row[k] for row in matrix) for k in range(3)]
    mae = sum(abs(i-j)*v for i, row in enumerate(matrix) for j, v in enumerate(row)) / n
    return dict(n=n, counts=cells, rates={k: v / n for k, v in cells.items()},
                joint_recall_by_class=joint, macro_joint_recall=sum(joint)/3 if all(support) else None,
                severe_joint_recall=joint[2],
                severe_joint_precision=by_class[2]["G1E1"]/predicted[2] if predicted[2] else None,
                severe_underestimated=sum(matrix[2][:2])/support[2] if support[2] else None,
                severe_as_minor=matrix[2][0]/support[2] if support[2] else None,
                est_mae=mae, est_f1=f1,
                est_precision=[matrix[k][k]/v if v else None for k, v in enumerate(predicted)],
                est_recall=[matrix[k][k]/v if v else None for k, v in enumerate(support)],
                location=location_metrics(positions, truth, predictions) if positions else None,
                joint_accuracy=a / n, geo_r1=(a+b) / n, est_accuracy=(a+c) / n,
                est_given_geo_correct=a / (a+b) if a+b else None,
                est_given_geo_wrong=c / (c+d) if c+d else None,
                est_macro_f1=sum(f1) / 3, confusion=matrix, counts_by_class=by_class)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path, nargs="?", default=BASELINE)
    parser.add_argument("--positions", type=Path)
    args = parser.parse_args()
    if args.manifest.name != "val_60.csv":
        parser.error("正式评测使用 val_60.csv")
    print(json.dumps(evaluate(manifest(args.manifest), load_predictions(args.predictions), args.positions), indent=2))
