"""Development-only checks of the one-sided simulation protocol."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from experiments.sides import method, rig, score
from scripts import check_sides as audit
from scripts.check_board import match
from scripts.rail_crosscheck import moved


class ReflectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = next(rig.sim.specimens(*rig.EXAMPLE))
        cls.t = rig.earlier.trials(cls.s, rig.NEW)

    def test_original_side_archive_addresses(self):
        ix = method.pairings(self.t)
        self.assertEqual(ix.shape, (2, 9))
        self.assertEqual(ix[0, 0], 1)
        self.assertEqual(ix[0, 1], 2)
        self.assertEqual(ix[1, 2], 2)
        np.testing.assert_array_equal(ix[0, [2, 4, 6, 8]], ix[1, [1, 3, 5, 7]])
        self.assertGreater(len(np.unique(ix[0, 3:])), 2)
        self.assertTrue(
            {c[1:] for c in rig.NEW[3:]}.isdisjoint({c[1:] for c in rig.OLD})
        )

    def test_grip_reflection(self):
        side, commands, h = rig.scene(self.s, rig.NEW, "plus")
        self.assertEqual(h, "rail")
        for before, after in zip(
            self.t, rig.earlier.trials(side, commands), strict=True
        ):
            np.testing.assert_array_equal(before.start, after.start * rig.FLIP)
            np.testing.assert_array_equal(
                before.driver[..., 1:], after.driver[..., 1:] * rig.FLIP
            )
        self.assertNotEqual(moved(self.s, "rail", 20), rig.sim.xml(self.s, "rail", 20))
        with self.assertRaises(ValueError):
            rig.scene(self.s, rig.NEW, "secret")

    def test_known_shape_uses_no_material(self):
        q = replace(self.s, friction=0.35, stiffness=0.22, gradient=0.0, height=0.152)
        u = rig.sim.action(q, rig.NEW[5])
        other = rig.known_shape(u.start)
        self.assertEqual(other, rig.known_shape(self.t[5].start))
        self.assertNotEqual(other.stiffness, q.stiffness)
        wrong = u.start.copy()
        wrong[1, 3, 0] += 0.01
        with self.assertRaises(AssertionError):
            rig.known_shape(wrong)

    def test_one_bit_and_observation_timing(self):
        # Distinct movements, identical diagnostics except a single channel.
        x = np.zeros((2, 9, 161, 13, 3), dtype=float)
        x[1, 0, 65, 6, 1] = 0.1
        x[1, 3:, 2:, 2:12, 0] = 0.02
        flags = np.zeros((2, 9, 161))
        flags[1, 3:, 2:] = 1.0
        doc, y, p = method.proposal("mechanical", x, flags, np.full(2, 0.5))
        self.assertEqual(method.SITES[doc["active"]["site"]], (0, 65, 1))
        self.assertAlmostEqual(y[0, 3, 9, 2, 0], 10.0)
        self.assertAlmostEqual(y[-1, 3, 9, 2, 0], 20.0)
        results = list(
            score.evaluate("000", "plus", (doc, y, p), (x[1], flags[1].astype(bool)))
        )
        self.assertEqual(len(results), 24)
        for r in results:
            active = r["method"].endswith(("_active", "_matched"))
            self.assertAlmostEqual(r["mm"], 0.0 if active else 10.0)
            self.assertAlmostEqual(r["outside"], 0.0 if active else 1.0)
            self.assertAlmostEqual(r["brier"], 0.0 if active else 0.25)
        self.assertEqual(
            doc["weights"],
            method.proposal("mechanical", x, flags * 0, np.full(2, 0.5))[0]["weights"],
        )

    def test_placement_is_marginalized_only_after_answer(self):
        # Equal prior means do not imply equal answers under the same cut.
        x = np.zeros((2, 9, 161, 13, 3))
        x[0, :, 2:, :, 2] = -0.01
        x[1, :, 2:, :, 2] = 0.01
        c = np.zeros((2, 9, 161))
        a = method.proposal("mechanical", x, c, np.full(2, 0.5))
        b = method.proposal("collapsed", x.mean(0, keepdims=True), c[:1], np.ones(1))
        np.testing.assert_allclose(a[1][0], b[1][0])
        self.assertGreater(abs(a[1][4] - b[1][4]).max(), 5.0)

    def test_impossible_shared_answer_retains_the_prior(self):
        prior = np.array([0.75, 0.25])
        q = method.update(np.array([[0.0, 1.0]]), {"site": 0, "cut": 50.0}, prior)
        np.testing.assert_allclose(q, np.stack([prior, prior]))

    def test_transformed_error_control(self):
        x = method.linear(self.t)
        y = x.copy()
        y[:, 2:, 2:12, 1] += 0.003
        e = np.zeros((9, 161), bool)
        book = method.Bank(y[None], e[None], x[None], x[None], self.t[0].start[1, None])
        menus = {
            name: (z, f, w)
            for name, z, f, w in method.variants(
                self.t[0].start, self.t, [(x, e), (x, e)], book
            )
        }
        first, second = menus["reflected"], menus["unturned"]
        for i in (1, 2):
            np.testing.assert_array_equal(first[i], second[i])
        np.testing.assert_array_equal(first[0][0], second[0][0])
        np.testing.assert_array_equal(
            first[0][1, ..., [0, 2]], second[0][1, ..., [0, 2]]
        )
        np.testing.assert_allclose((first[0][1] + second[0][1]) / 2, x, atol=1e-10)
        self.assertAlmostEqual(float(abs(first[0][1] - second[0][1]).max()), 0.006)

    def test_guard_stratification_and_pairing(self):
        keys = [f"{i:03d}" for i in range(24)]
        rng = np.random.default_rng(468)
        rows = [
            {
                "case": k,
                "side": s,
                "method": name,
                **{
                    f: float(rng.random())
                    for f in ("brier", "edge_mm", "change_mm", "mm", "outside")
                },
            }
            for k in keys
            for s in rig.HOLDOUT
            for name in sorted(audit.ALL)
        ]
        quality = [
            {
                "phase": "test",
                "side": "absent",
                "clearance_mm": 1.0,
                "depth_mm": 4.0,
                "peak_N": 0.0,
                "tracking_mm": 0.7,
                "accel_m_s2": 0.0,
            }
        ]
        out = score.verdict(keys, rows, quality, False)
        matrix = {(r["case"], r["side"], r["method"]): r for r in rows}
        weights = (
            np.random.default_rng(149273).multinomial(24, [1 / 24] * 24, 20000) / 24
        )
        for group, sides in audit.SETS.items():
            ref = audit.estimate(
                keys, matrix, {("test", "000", "absent"): False}, sides, weights
            )
            match(out[group], ref)
            for t in ref.values():
                self.assertEqual(sum(t["rivals"].values()), 20000)
                self.assertEqual(t["conditions"]["all_valid"], group != "absent")
                self.assertNotEqual(t["rival"], t["method"])


if __name__ == "__main__":
    unittest.main()
