"""Small checks of the comparison methods without fitting catalogue models."""

import importlib.util
import unittest

import numpy as np

HAS_BASELINES = all(importlib.util.find_spec(m) for m in ("sklearn", "pandas", "pyarrow"))
if HAS_BASELINES:
    from baselines.attributes import parse
    from baselines.clustering import cluster_keep, decide_keep, robust_z
    from baselines.predict import level_order, levels


@unittest.skipUnless(HAS_BASELINES, "Install the baselines extra")
class BaselineTests(unittest.TestCase):
    def test_clustering_applies_absolute_and_relative_thresholds(self):
        groups = np.array([0, 0, 1, 1, 2])
        keep = decide_keep(groups, np.array([8.0, 7.0, 5.0, 5.0, 3.0]))
        self.assertEqual(keep.tolist(), [True, True, False, False, False])
        self.assertFalse(decide_keep(groups, np.full(5, 4.0)).any())
        self.assertEqual(
            decide_keep(np.zeros(3), np.array([5.0, 3.0, 1.0])).tolist(), [True, False, False]
        )
        np.testing.assert_array_equal(robust_z(np.ones(4)), np.zeros(4))

    def test_tiny_clusters_and_zero_variance(self):
        x = np.ones((6, 4))
        directions = np.zeros((4, 1))
        self.assertTrue(cluster_keep(x[:2], np.zeros(2), directions).all())
        self.assertFalse(cluster_keep(x, np.zeros(6), directions).any())

    def test_category_priority_precedes_colour(self):
        requests, _, _ = parse("black jeans")
        classifiers = {
            "cat:trousers": np.array([0.9, 0.2, 0.9]),
            "colour:black": np.array([0.2, 0.9, 0.9]),
        }
        fractions, required, status = levels(requests, classifiers, None, 3)
        self.assertEqual(status, "ok")
        self.assertEqual(required, [1, 4])
        order = level_order(np.arange(3), np.array([0.8, 0.99, 0.4]), fractions)
        self.assertEqual(order.tolist(), [2, 0, 1])
