"""A calibrated cylinder with analytic first ray intersections."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from forge.depth import first_depth, footprint, reconstruct_depth, visible_diagnostic
from forge.depth_lab import scene
from forge.lab import replay
from scripts import rope_depth


def fixture():
    rows, cols = np.indices((180, 320))
    k = np.array([[475.0, 0.0, 159.5], [0.0, 475.0, 89.5], [0.0, 0.0, 1.0]])
    radius = 0.014
    x = (cols - k[0, 2]) / 475.0
    y = (rows - k[1, 2]) / 475.0
    center = 0.82
    disc = center**2 - (1 + y**2) * (center**2 - radius**2)
    first = (center - np.sqrt(np.maximum(disc, 0.0))) / (1 + y**2)
    mask = (disc > 0) & (abs(x * first) < 0.18)
    depth = np.where(mask, first, 1.05)
    return k, depth, mask


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k, cls.depth, cls.mask = fixture()
        cls.scan = reconstruct_depth(cls.depth, cls.k, cls.mask, 1.0)

    def test_known_axis(self):
        a = self.scan
        p = a.axis @ a.rotation.T + a.origin
        self.assertLess(abs(a.radius - 0.014), 0.0015)
        self.assertLess(abs(p[:, 2].mean() - 0.82), 0.0015)
        self.assertLess(abs(p[:, 1]).max(), 0.001)
        self.assertGreater(a.report["mask_iou"], 0.88)
        self.assertLess(a.report["corrected"]["median_mm"], 1.25)
        self.assertGreater(a.report["surface"]["median_mm"], 3.0)
        np.testing.assert_allclose(a.rotation.T @ a.rotation, np.eye(3), atol=1.0e-9)

    def test_depth_withholding(self):
        row, col = np.indices(self.depth.shape)
        changed = self.depth.copy()
        changed[self.mask & ((col + 2 * row) % 5 == 0)] += 0.05
        alt = reconstruct_depth(changed, self.k, self.mask, 1.0)
        np.testing.assert_array_equal(alt.axis, self.scan.axis)
        self.assertEqual(alt.radius, self.scan.radius)
        self.assertGreater(alt.report["corrected"]["median_mm"], 15.0)

    def test_bad_observation(self):
        bad = self.mask.copy()
        bad[:, 156:160] = False
        with self.assertRaisesRegex(ValueError, "Disconnected"):
            reconstruct_depth(self.depth, self.k, bad, 1.0)
        with self.assertRaises(ValueError):
            reconstruct_depth(self.depth, self.k, self.mask, 0.001)
        with self.assertRaises(ValueError):
            reconstruct_depth(self.depth, self.k, self.mask[1:], 1.0)

    def test_model_is_hypothetical(self):
        doc, stats = scene(self.scan)
        self.assertIsNone(doc["observation"])
        self.assertNotIn("shape_goal", doc)
        self.assertEqual(stats["geometry"], "axis")
        t, est = replay(doc)
        self.assertFalse(t.observed[:, t.free].any())
        self.assertGreater(np.max(np.abs(est[-1] - t.start[1])), 0.0001)

    def test_large_frame(self):
        # The old local crop heuristic omitted silhouettes just outside the
        # foreground support. Two corner pixels force a >600k bounding box.
        mask = np.zeros((900, 900), dtype=bool)
        mask[2, 2] = mask[-3, -3] = True
        mask[450, 450] = True
        k = self.k.copy()
        k[:2, 2] = 450
        v = footprint(np.array([[0.0, -0.1, 1.0], [0.0, 0.1, 1.0]]), 0.005, k, mask)
        self.assertGreater(v, 0)
        self.assertLess(v, 1.0)
        broad = footprint(
            np.array([[-0.84, -0.84, 1.0], [0.84, 0.84, 1.0]]), 0.006, k, mask
        )
        self.assertTrue(0.0 < broad < 1.0)

    def test_decision_precedes_planning(self):
        with TemporaryDirectory() as directory:
            dest = Path(directory)
            with (
                patch.object(rope_depth, "load", return_value=self.scan),
                patch.object(rope_depth, "scene", side_effect=ValueError("no action")),
                self.assertRaisesRegex(ValueError, "no action"),
            ):
                rope_depth.inspect(dest, dest, dest / "report.json", {})
            saved = json.loads((dest / "geometry.json").read_text())
            self.assertEqual(saved["decision"], rope_depth.outcome(self.scan.report))
            self.assertNotIn("planning", saved)

    def test_ray_visibility(self):
        ray = np.array([[0.0, 0.0, 1.0], [0.4, 0.0, 1.0]])
        base = np.array([[0.0, -0.3, 1.0], [0.0, 0.3, 1.0]])
        a = base + [0.0, 0.0, 0.03]
        b = base - [0.0, 0.0, 0.03]
        self.assertAlmostEqual(first_depth(ray, a, 0.03)[0], 1.0, places=12)
        self.assertAlmostEqual(first_depth(ray, b, 0.03)[0], 0.94, places=12)
        diagnostic = visible_diagnostic(ray, np.ones(2), b, 0.03)
        self.assertAlmostEqual(diagnostic["truncated_mm"], 60.0)
        self.assertEqual(diagnostic["misses"], 1)
        cap = np.array([[0.0, 0.0, 1.0], [0.0, 0.5, 1.0]])
        self.assertAlmostEqual(first_depth(ray, cap, 0.02)[0], 0.98)
        self.assertTrue(np.isinf(first_depth(ray, cap, 0.02)[1]))

    def test_missing_evaluation_pixels(self):
        v, u = np.indices(self.depth.shape)
        for val in [0.0, np.nan]:
            d = self.depth.copy()
            d[self.mask & ((u + 2 * v) % 5 == 0)] = val
            fit = reconstruct_depth(d, self.k, self.mask, 1.0)
            self.assertEqual(fit.report["scored_pixels"], 0)
            for k in (
                "axis",
                "ray_shift",
                "surface",
                "recentered",
                "rotation",
                "origin",
            ):
                np.testing.assert_array_equal(getattr(fit, k), getattr(self.scan, k))
            with self.assertRaisesRegex(ValueError, "Insufficient hidden depth"):
                rope_depth.outcome(fit.report)

    def test_incompatible_goal(self):
        # Twice the length cannot be recovered by merely translating the origin.
        long = replace(self.scan, axis=2.0 * self.scan.axis)
        doc, d = scene(self.scan, long)
        self.assertIsNone(doc["observation"])
        diag = d["decision"]["checks"]
        self.assertGreater(diag["final_anchor_to_goal_mm"], 100.0)
        self.assertAlmostEqual(diag["length_gap_fraction"], 1.0)
        self.assertEqual(len(diag["members"]), 4)
        for m in diag["members"]:
            self.assertLess(m["worst_grip_error_mm"], 1.0e-8)
        self.assertLessEqual(
            d["decision"]["searched"]["max_mm"], d["decision"]["direct"]["max_mm"]
        )
