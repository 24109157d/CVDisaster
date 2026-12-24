import csv
import json
import unittest

from benchmark import BASELINE, evaluate, load_predictions
from impact import SEEDS, assignment, compare, historical, impact


class BenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with BASELINE.open(newline="", encoding="utf8") as stream:
            cls.truth = {int(r["sample_id"]): int(r["true_label"]) for r in csv.DictReader(stream)}
        cls.predictions = load_predictions(BASELINE)

    def test_baseline(self):
        scores = evaluate(self.truth, reversed(self.predictions))
        self.assertEqual(scores["counts"], dict(G1E1=914, G1E0=402, G0E1=243, G0E0=90))
        self.assertAlmostEqual(scores["macro_joint_recall"], (354/575 + 287/609 + 273/465)/3)
        self.assertEqual(scores["severe_joint_recall"], 273/465)
        self.assertEqual(scores["severe_joint_precision"], 273/419)
        self.assertEqual(scores["severe_underestimated"], 127/465)
        self.assertEqual(scores["severe_as_minor"], 17/465)
        self.assertEqual(scores["est_mae"], 518/1649)
        old = json.loads((BASELINE.parent / "result.json").read_text(encoding="utf8"))
        self.assertEqual(scores["est_accuracy"], old["all"]["combined"]["accuracy"])
        self.assertAlmostEqual(scores["est_macro_f1"],
                               old["all"]["combined"]["classification_report"]["macro avg"]["f1-score"])
        for key, group in (("correct", "geo_correct"), ("wrong", "geo_incorrect")):
            self.assertEqual(scores["est_given_geo_" + key], old[group]["combined"]["accuracy"])

    def test_empty_group(self):
        rows = [r for r in self.predictions if r[0] == r[1]]
        truth = {q: self.truth[q] for q, _, _ in rows}
        self.assertIsNone(evaluate(truth, rows)["est_given_geo_wrong"])
        result = impact(truth, rows, rows)
        for field in ("correction_rate", "harm_rate", "change_rate"):
            self.assertIsNone(result[field])

    def test_historical_impact(self):
        result = historical(self.truth, BASELINE)
        self.assertEqual(result["geo_errors"], 333)
        self.assertEqual(result["counts"]["both_correct"], 243)
        self.assertEqual(result["counts"]["wrong_same"], 90)
        self.assertEqual(result["change_rate"], 0)
        self.assertIsNone(result["retrieved_minus_shuffled_pp"])
        other = BASELINE.parents[1] / "4372858/predictions.csv"
        comparison = compare(self.truth, self.predictions, load_predictions(other))
        self.assertEqual(comparison["joint_gain_pp"], 0)

    def test_shuffle(self):
        for seed in SEEDS:
            mapping = assignment(self.truth, seed)
            self.assertEqual(set(mapping.values()), set(self.truth))
            self.assertTrue(all(q != s for q, s in mapping.items()))
            self.assertEqual(mapping, assignment(reversed(self.truth), seed))

    def test_invalid_lists(self):
        for rows in (self.predictions[1:], self.predictions + self.predictions[:1]):
            with self.assertRaises(ValueError):
                evaluate(self.truth, rows)
