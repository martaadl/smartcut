"""Synthetic tests for calibration, export, scoring and fixed-depth comparisons."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_EVALUATION = all(importlib.util.find_spec(name) for name in ("pandas", "pyarrow"))
if HAS_EVALUATION:
    import pandas as pd

    from evaluation import audit, calibrate, example, predict
    from evaluation.components import component_ranks, normalize
    from evaluation.evaluate_method import load_ranking_file, load_reference


@unittest.skipUnless(HAS_EVALUATION, "Install the evaluation extra")
class EvaluationTests(unittest.TestCase):
    def test_phrase_scores_and_full_query_fallback(self):
        photo = np.array([0.2, 0.8, 0.6])
        np.testing.assert_array_equal(component_ranks(photo, np.empty((3, 0)), -1), [3, 1, 2])
        np.testing.assert_allclose(normalize(np.ones(6)), 0.5)
        np.testing.assert_array_equal(component_ranks(photo, photo[:, None], 0), [3, 1, 2])
        with self.assertRaises(ValueError):
            component_ranks(photo, photo[:, None], 1)

    def test_calibration_sweeps_distinct_observed_gaps(self):
        # The two equal gaps must enter together, so they can't be separated by fitting.
        fit = calibrate.fit([0.20, 0.01, 0.10, 0.10], [0, 1, 1, 0])
        self.assertEqual(fit["margin"], 0.10)
        self.assertTrue(fit["feasible"])
        self.assertAlmostEqual(fit["precision"], 2 / 3)
        self.assertEqual(fit["recall"], 1)
        self.assertFalse(calibrate.fit([0, 0], [1, 0])["feasible"])
        for x, y in [([1], [0]), ([-0.2], [1]), ([0.3], [2]), ([0, 1], [1])]:
            with self.assertRaises(ValueError):
                calibrate.fit(x, y)

    def test_calibration_drops_only_unclear_or_missing_reviews(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "reviews.parquet"
            pd.DataFrame(
                {
                    "dev": [1, 2, 3, 4, 16],
                    "label": ["yes", "no", "unclear", "missing", "yes"],
                    "gap": [0, 0.2, 0, 0.2, 0.1],
                }
            ).to_parquet(path)
            fits = calibrate.calibrate(path)
        self.assertEqual(fits["F2_15"]["examples"], 2)
        self.assertEqual(fits["F2_50"]["examples"], 3)
        self.assertEqual(fits["F1_50"]["margin"], 0.1)

    def test_prefix_feasibility_including_disjoint_windows(self):
        def diagnose(labels, k):
            return audit.diagnose(np.cumsum(labels), np.arange(1, len(labels) + 1), sum(labels), k)

        self.assertEqual(diagnose([0, 0], 1), "no_known_match")
        self.assertEqual(diagnose([0, 0, 1, 1], 4), "unattainable")
        self.assertEqual(diagnose([1, 1, 1], 1), "too_short")
        self.assertEqual(diagnose([1, 0], 2), "too_long")
        self.assertEqual(diagnose([1, 1, 0, 0, 1], 4), "between_windows")
        self.assertEqual(diagnose([1, 1, 0, 0, 1], 5), "passes")

    def test_unknowns_count_towards_depth_but_leave_precision_unchanged(self):
        rows = pd.DataFrame(
            dict(
                query_id=["q"] * 3,
                variant_id=["a", "b", "c"],
                rank=[1, 2, 3],
                kept=[True, True, False],
            )
        )
        labels = rows[["query_id", "variant_id"]].assign(grade=[np.nan, 2, 0])
        curve, summary = audit.audit(rows, labels)
        self.assertEqual(summary["known"], 1)
        self.assertEqual(summary["returned"], 2)
        self.assertEqual(curve.precision.iloc[1], 1.0)
        self.assertEqual(curve.precision.iloc[2], 0.5)
        with self.assertRaises(ValueError):
            audit.audit(rows.assign(kept=[False, True, False]), labels)
        with self.assertRaises(ValueError):
            audit.audit(rows.iloc[:2], labels)

    def test_example_runs_the_team_evaluator_and_repeats_the_same_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            example.run(root)
            row = pd.read_csv(root / "metrics" / "team_cutoff.csv").iloc[0]
            self.assertEqual((row.TP, row.FP, row.FN), (4, 1, 1))
            self.assertAlmostEqual(row.f1, 0.8)
            counts = json.loads((root / "audit" / "summary.json").read_text())
            self.assertEqual(counts["queries_by_outcome"], {"passes": 2})
            path = root / "predictions" / "ranking_SmartCut.csv.gz"
            [(_, ranks, _)] = load_ranking_file(path)
            self.assertEqual(sorted(ranks.groupby("query_id").kept.sum()), [1, 4])
            # Prediction can also run with only pair IDs and no grades on disk.
            blind = root / "blind"
            blind.mkdir()
            labels, _, _ = load_reference(root / "reference")
            labels[["query_id", "variant_id"]].to_parquet(blind / "gemini_judgments.parquet")
            predict.export(predict.from_catalogue(root / "processed", blind), root / "repeat")
            self.assertEqual(path.read_bytes(), (root / "repeat" / path.name).read_bytes())
