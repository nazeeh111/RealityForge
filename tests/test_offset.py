"""Interval geometry, common error, selectors and independent statistics."""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from experiments.offset import method as m
from experiments.offset import rig, score
from forge import offset
from scripts import check_offset
from scripts.check_board import match


class OffsetTest(unittest.TestCase):
    def test_witness(self):
        q = [[51.0, 0.0], [71.0, 20.0]]
        r = offset.design(q, [0, 1], [2, 2], [[0.0, 7.0], [7.0, 0.0]], 1, 25)
        self.assertEqual(r["diameter"], 7.0)
        self.assertEqual(r["radius"], 0.5)
        w = r["witness"]
        for i in range(2):
            self.assertLessEqual(
                np.max(
                    abs(np.array(w["values"]) - np.array(q)[:, i] - w["offsets"][i])
                ),
                1.0,
            )
        np.testing.assert_array_equal(
            offset.feasible(q, w["values"], 1.0, 25.0), [0, 1]
        )

    def test_common_zero(self):
        q = [[10.0, 0.0], [0.0, 10.0]]
        d = [[0.0, 7.0], [7.0, 0.0]]
        for shared, n, diam in [(True, 2, 0.0), (True, 1, 7.0), (False, 2, 7.0)]:
            self.assertEqual(
                offset.design(q, [0, 1], [1, 1], d, 2.0, 500.0, n, shared=shared)[
                    "diameter"
                ],
                diam,
            )
        np.testing.assert_array_equal(offset.feasible(q, [36.0, 25.0], 2.0, 500.0), [0])
        self.assertEqual(offset.feasible(q, [0.0, 0.0], 2.0, 500.0).size, 0)
        self.assertEqual(offset.feasible(q, [0.0, 0.0], 5.0, 500.0).size, 2)
        self.assertIsNone(offset.decision([[0, 1]], []))

    def test_enumerate_intersections(self):
        for bias, width in itertools.product((0, 1, 3), (0, 1, 2)):
            sample = range(-bias, bias + 1)
            for a, b in itertools.product(range(-5, 6), repeat=2):
                x = np.array([a, b])
                intersects = any(
                    np.max(abs(x + u - v)) <= 2 * width for u in sample for v in sample
                )
                self.assertEqual(bool(offset.radius(x, bias) <= width), intersects)

    def test_require_reset_and_same_axis(self):
        q = [[1, 0], [4, 7], [10, 15], [-3000, 1000]]
        d = [[0, 3], [3, 0]]
        r = offset.design(q, [0, 0, 1, 2], [0, 0, 0, 1], d, 1, 50)
        self.assertIn(r["indices"], ([0, 2], [1, 2]))
        for act, axis in [([0, 0, 0, 0], [1] * 4), ([1, 2, 3, 4], [0, 1, 2, 3])]:
            with self.assertRaises(ValueError):
                offset.design(q, act, axis, d, 1, 2)
        with self.assertRaises(ValueError):
            offset.design(q, [0, 0, 1, 2], [0] * 4, d, -1, 2)

    def test_menu(self):
        t = {
            "prior": [0.4, 0.0, 0.6],
            "reset": {"members": [{"surface": "model"}] * 3},
            "supports": ["model"] * 3,
            "moves": [
                {"distance": [0, 5, 8], "contact": [0] * 3},
                {"distance": [6, 9, 0], "contact": [0] * 3},
            ],
            "queries": [
                {"move": 0, "axis": 2, "read": [10.0, 9.0, 0.0]},
                {"move": 1, "axis": 2, "read": [0.0, 9.0, 10.0]},
            ],
        }
        q = offset.solve(t, 2, 20, 0)
        self.assertEqual(q["choice"], {"move": 1, "regret": 6.0})
        self.assertEqual(q["active"], [0, 2])
        one = offset.solve(t, 2, 20, 0, [15.0, 5.0])
        self.assertEqual(one["retained"], [0])
        self.assertEqual(one["choice"], {"move": 0, "regret": 0.0})
        self.assertIsNone(offset.solve(t, 2, 20, 0, [999.0, 999.0])["choice"])
        with self.assertRaises(ValueError):
            offset.match(one, {**one, "retained": [1]})

    def test_coverage_and_rejection(self):
        pred = np.array([[0.0, 30.0, 100.0], [0.0, -30.0, 100.0]])
        for a, b in ((6, True), (6.00001, False)):
            self.assertEqual(m.guaranteed(pred, np.array([a, 0.0]), 0), (b, b))
        actual = np.array([6.00001, 0.0])
        self.assertFalse(
            m.memberships(pred, actual + m.PERTURBATION, "joint")[:, 0].all()
        )
        z = np.array([[700.0, 800.0]])
        self.assertFalse(m.memberships(pred, z, "joint").any())
        self.assertTrue(m.memberships(pred, z, "nearest").any())

    def test_reset_tolerance(self):
        pred = np.array([[0.0, 0.0, 0.0], [11.0, 20.0, 45.0]])
        # A ten millimetre difference is still feasible on the closed boundary.
        edge = np.array([[1.0, 22.0]])
        np.testing.assert_array_equal(
            m.memberships(pred, edge, "reset"), [[True, True, False]]
        )
        z = np.array([[1.0, 23.0]])
        np.testing.assert_array_equal(
            m.memberships(pred, z, "reset"), [[False, True, False]]
        )
        np.testing.assert_array_equal(
            m.memberships(pred, z, "joint"), [[True, True, False]]
        )

    def test_all_masks(self):
        rng = np.random.default_rng(176)
        for mode in m.POLICIES:
            if mode == "none":
                continue
            n = 1 if mode.endswith("one") else 2
            for _ in range(4):
                pred = rng.uniform(-35.0, 35.0, (n, 3))
                actual = rng.normal(size=(n, 1)) * 15.0
                labels = m.memberships(pred, actual.T + m.PERTURBATION[:, :n], mode) @ [
                    1,
                    2,
                    4,
                ]
                np.testing.assert_array_equal(
                    labels, check_offset.masks(actual - pred, mode)
                )

    def test_wrong_program(self):
        s = next(rig.scene.sim.specimens(*rig.EXAMPLE))
        t = rig.scene.earlier.trials(s, rig.MOVES)
        self.assertFalse({v[1:] for v in rig.MOVES[3:]} & {v[1:] for v in rig.OLD})
        self.assertNotEqual(s.stiffness, rig.nominal(t, 0).stiffness)
        t[3], t[4] = t[4], t[3]
        with self.assertRaises(AssertionError):
            rig.check_inputs(t, s)
        self.assertEqual(len(check_offset.PAIR), 54)
        self.assertEqual(len(check_offset.ASK), 18)

    def test_resampling(self):
        keys = [f"{k:03d}" for k in range(24)]
        rng = np.random.default_rng(346)
        rows = [
            {
                "case": k,
                "side": s,
                "rule": rule,
                **{
                    f: float(rng.random())
                    for f in ("mm", "edge_mm", "change_mm", "brier", "outside")
                },
            }
            for k, s, rule in itertools.product(keys, rig.ALL, score.ALL_NAMES)
        ]
        q = [
            {
                "stage": "reference",
                "side": "ball",
                "clearance_mm": 1.0,
                "peak_N": 6.0,
                "depth_mm": 0.0,
                "accel_m_s2": 0.0,
                "tracking_mm": 0.0,
            }
        ]
        out = score.quality_summary(keys, rows, q, False)
        data = {(r["case"], r["side"], r["rule"]): r for r in rows}
        match(
            out,
            check_offset.results(
                data, keys, {("reference", "012", "ball"): False}, False
            ),
        )
        for group, items in out.items():
            for v in items.values():
                self.assertEqual(sum(v["rivals"].values()), 20000)
                self.assertNotIn(m.FULL, v["rivals"])
                self.assertEqual(v["conditions"]["numerics"], group != "stress")


if __name__ == "__main__":
    unittest.main()
