"""The ranking and cutoff have different jobs. Test them independently."""

import unittest

import numpy as np

from smartcut import cutoff, rank
from smartcut.retrieval import fuse, positions


class SmartCutTests(unittest.TestCase):
    def test_k_counts_photo_hits_but_returns_the_fused_prefix(self):
        photo = [0.51, 0.49, 0.46, 0.42, 0.21]
        joint = [0.44, 0.39, 0.22, 0.55, 0.20]
        result = rank(photo, joint)
        self.assertEqual(result.k, 3)
        self.assertEqual(result.selected.tolist(), [0, 1, 3])
        np.testing.assert_allclose(result.scores[3], 0.60 / 34 + 0.40 / 31)
        self.assertEqual(rank(photo, photo).selected.tolist(), [0, 1, 2])

    def test_multiple_queries_share_the_threshold(self):
        self.assertEqual(cutoff([0.5, 0.44, 0.43]), 3)
        self.assertEqual(cutoff([0.5, 0.38, 0.36]), 1)
        self.assertEqual(cutoff([-0.5, -0.6, -0.7]), 1)
        self.assertEqual(cutoff([]), 0)
        self.assertEqual(rank([], []).selected.tolist(), [])

    def test_inclusive_boundary_and_ties(self):
        self.assertEqual(cutoff([1, 0.75, 0.75, 0.50], margin=0.25), 3)
        self.assertEqual(cutoff([0.1, 0.1, 0.1], margin=0), 3)
        self.assertEqual(rank([0.5, 0.5, 0.8], [0.2, 0.2, 0.2]).order.tolist(), [2, 0, 1])
        self.assertEqual(fuse([2, 1], [1, 2], weight=0.5)[0].tolist(), [1, 0])

    def test_rank_permutation_and_score_order(self):
        rng = np.random.default_rng(12)
        a, b = rng.normal(size=(2, 50))
        result = rank(a, b)
        np.testing.assert_array_equal(positions(result.order)[result.order], np.arange(1, 51))
        self.assertTrue(np.all(np.diff(result.scores[result.order]) <= 0))
        np.testing.assert_array_equal(rank(a, b, weight=1).order, np.argsort(-a))
        np.testing.assert_array_equal(rank(a, b, weight=0).order, np.argsort(-b))

    def test_invalid_inputs_fail_early(self):
        for values in ([np.nan], [np.inf], [[1, 2]]):
            with self.assertRaises(ValueError):
                cutoff(values)
        for margin in (-0.01, np.inf, np.nan):
            with self.assertRaises(ValueError):
                cutoff([1], margin=margin)
        with self.assertRaises(ValueError):
            rank([0.1], [0.1, 0.2])
        for values in ([1, 1], [0, 1], [1, 3], [2.0, 1.0]):
            with self.assertRaises(ValueError):
                fuse(values, [1, 2])
        with self.assertRaises(ValueError):
            fuse([1], [1], weight=1.1)
