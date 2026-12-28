"""Stability of a geometry-only suggestion for one isolated marker."""

import unittest

import numpy as np

from forge.repair import insertions


class Insertion(unittest.TestCase):
    def setUp(self):
        self.x = np.repeat(
            [[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.035, 0.002, 0.0]]],
            2,
            0,
        )
        self.edges = [[0, 1], [1, 2]]

    def test_order_and_bound(self):
        best = insertions(self.x, self.edges)
        one = best["alternatives"][0]
        self.assertEqual(one["edges"], [[0, 3], [3, 1], [1, 2]])
        self.assertAlmostEqual(one["offset_mm"], 2.0)
        self.assertAlmostEqual(best["ranking_radius_mm"], (65.0 - 2) / 4.0)
        g = np.random.default_rng(922)
        for _ in range(48):
            z = g.standard_normal(self.x.shape)
            z /= np.linalg.norm(z, axis=-1, keepdims=True)
            test = self.x + 0.00099 * best["ranking_radius_mm"] * z
            self.assertEqual(
                insertions(test, self.edges)["alternatives"][0]["span"], [0, 1]
            )

    def test_tie_and_failure(self):
        self.x[:, 3] = [0.05, 0.05, 0]
        self.assertAlmostEqual(insertions(self.x, self.edges)["ranking_radius_mm"], 0.0)
        with self.assertRaises(ValueError):
            insertions(self.x, [[0, 1], [1, 0]])
        with self.assertRaises(ValueError):
            insertions(self.x[:1], self.edges)
