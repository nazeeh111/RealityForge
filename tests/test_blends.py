"""Hindsight constraints with exact small examples and independent arithmetic."""

import subprocess
import unittest

import numpy as np

from forge import hull
from forge.sources import ROOT
from scripts import frame_bounds


class Blends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/instant.mk"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )

    def test_common_weights(self):
        e = np.zeros((2, 3, 3))
        e[0, 1:, 0] = -5
        e[1, 0, 0] = 2
        low, high, _ = hull.certify(e, *hull.bound(e))
        self.assertLessEqual(low, 2.0 / 3.0)
        self.assertAlmostEqual(high, 2.0 / 3.0, places=4)
        # Each separate marker can reach zero error but the same blend cannot.
        for point in range(3):
            self.assertLess(
                hull.certify(
                    e[:, point : point + 1], *hull.bound(e[:, point : point + 1])
                )[1],
                1e-4,
            )

    def test_changing_poses(self):
        e = np.zeros((2, 3, 2, 3))
        e[0, 0, :, 2] = 6
        e[1, 1:, :, 2] = 6
        lower, upper, _ = hull.certify(e, *hull.bound(e))
        self.assertAlmostEqual(lower, 2.0, places=4)
        self.assertGreaterEqual(upper, 2.0 - 1e-9)
        self.assertLess(upper - lower, 1.0e-4)
        frames = e.transpose(1, 2, 3, 0)
        lo, hi = frame_bounds.evaluate(frames, frame_bounds.solve(frames))
        np.testing.assert_allclose(hi, 0, atol=1e-5)
        self.assertTrue(np.all(lo <= hi + 1e-9))

    def test_repeated_model(self):
        e = np.full((12, 2, 3), 4.0)
        d = hull.certify(e, *hull.bound(e))
        self.assertAlmostEqual(d[0], 4 * np.sqrt(3))
        self.assertAlmostEqual(d[1], 4 * np.sqrt(3))
        with self.assertRaises(ValueError):
            hull.certify(e, np.zeros(12), np.ones(12) / 12)
        with self.assertRaises(ValueError):
            hull.bound(np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            frame_bounds.solve(np.full((10, 2, 3, 5), np.nan))

    def test_enclosure(self):
        rng = np.random.default_rng(4301)
        poses = rng.standard_normal((20, 6, 3, 2))
        lows, highs = frame_bounds.evaluate(poses, frame_bounds.solve(poses))
        for pose, l, h in zip(poses, lows, highs, strict=True):
            # An independent scalar search for a two-model optimum.
            a, b = 0.0, 1.0

            def f(x, e=pose):
                return np.linalg.norm(
                    e[..., 0] * x + e[..., 1] * (1 - x), axis=1
                ).mean()

            for _ in range(72):
                one, two = (2 * a + b) / 3, (a + 2 * b) / 3
                if f(one) < f(two):
                    b = two
                else:
                    a = one
            ref = f((a + b) / 2)
            self.assertLessEqual(l, ref + 1e-9)
            self.assertGreaterEqual(h + 1e-9, ref)
