"""Stress tests of the prospective grip limits and accounting."""

import subprocess
import unittest
from dataclasses import replace

import numpy as np

from experiments.clearance import method, rig, score
from experiments.fixture_data import specimens
from forge.sources import ROOT


class Limits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = next(specimens(*rig.DEV))
        subprocess.run(
            ["make", "-f", "native/banks.mk", "banks"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )

    def test_wrong_command(self):
        programs = rig.trials(self.sample, rig.NEW)
        score.verify_commands(programs, self.sample)
        programs[4], programs[5] = programs[5], programs[4]
        with self.assertRaisesRegex(ValueError, "grip programs"):
            score.verify_commands(programs, self.sample)
        with self.assertRaisesRegex(ValueError, "grip programs"):
            score.verify_commands(rig.trials(self.sample, rig.OLD), self.sample)

    def test_clearance(self):
        for s in specimens(*rig.HISTORY):
            self.assertGreater(min(map(rig.margin, rig.trials(s, rig.OLD))), 0)
        bad = [("down", 0, 0, -150, 0, 0, -150)]
        with self.assertRaisesRegex(ValueError, "clearance"):
            rig.trials(self.sample, bad)
        for s in [
            replace(self.sample, rise=0.311, sag=0.103, half=h, twist=0.016)
            for h in (0.275, 0.31)
        ]:
            self.assertGreater(min(map(rig.margin, rig.trials(s, rig.NEW))), 0)

    def test_capsule_axis(self):
        # A long segment crosses the middle of a rail. Both endpoints
        # are outside the capsule. A parallel segment reaches its end cap.
        s = self.sample

        def depth(u, v):
            x = np.array([[[u, v]]], float) + np.array([0, -0.044, s.height - 0.024])
            return rig.diagnostics(
                s, "rail", x, np.zeros((1, 1)), np.zeros((1, 1)), 0.0
            )["depth_mm"]

        radius = 1000 * (s.radius + 0.037)
        self.assertAlmostEqual(depth([0, -0.1, 0], [0, 0.1, 0]), radius)
        self.assertAlmostEqual(depth([0.125, 0, 0], [0.2, 0, 0]), radius - 5.0)
        self.assertAlmostEqual(depth([-0.5, 0, 0.01], [0.5, 0, 0.01]), radius - 10.0)
        self.assertAlmostEqual(depth([0.15, 0, 0.04], [0.2, 0, 0.09]), 0.0)

    def test_zero_price_ranking_is_not_enough(self):
        prior = np.ones(2)
        rows = 1 - np.array([[0.24, 0.40], [0.24, 0.0]])
        self.assertEqual(method.common_with_skip(prior, rows, 0), 0)
        self.assertEqual(method.common_with_skip(prior, rows, 0.25), 1)

    def test_zero_error_and_offsets(self):
        q = {"site": 0, "cut": 10.0, "no": 0, "yes": 1}
        c = np.array([10.0, 0.0, 5.0, 5.0, 5.0, 5.0])
        r = score.evaluate(q, [10.0], c, c, np.zeros(6))
        self.assertAlmostEqual(r[0], 10.0 * 2 / 3 + method.PRICE)
        self.assertAlmostEqual(r[1], 5.0 + method.PRICE)
        self.assertAlmostEqual(r[2], 5.0)
        self.assertEqual(r[-1], 1.0)
        self.assertEqual(
            score.evaluate(method.fixed(1), [10.0], c, c, np.zeros(6)),
            (0.0, 0.0, 0.0, 0.0, 0.0),
        )

    def test_oracle(self):
        # Three groups, two opposing responses. The third duplicates one.
        costs = [
            np.array([[0, 10, 10, 10, 10, 10]]),
            np.array([[10, 0, 10, 10, 10, 10]]),
        ]
        worlds = [(costs[i], np.full(9, 30.0 * i)) for i in (0, 1, 1)]
        row = score.oracle("000", worlds)[0]
        self.assertAlmostEqual(row["upper_mm"], 5.0)
        self.assertAlmostEqual(row["lower_mm"], 5.0)
        self.assertAlmostEqual(row["fixed_mm"], 10.0)
        self.assertAlmostEqual(row["with_skip_mm"], method.PRICE)

    def test_averaging_is_outside_the_maximum(self):
        a = np.zeros((2, 5))
        b = a.copy()
        a[0, 0] = 6.0
        b[1, 0] = 10.0
        pair = [([("rule", v)], [], np.zeros(2)) for v in [a, b]]
        self.assertEqual(score.compress("000", "known", pair)[0]["worst_mm"], 8.0)

    def test_limits_are_independent(self):
        d = {
            "clearance_mm": 0.001,
            "depth_mm": 1.0,
            "peak_N": 5.0,
            "accel_m_s2": 0.01,
            "tracking_mm": 5.0,
        }
        self.assertTrue(score.standards(d))
        for key, value in d.items():
            self.assertFalse(
                score.standards(
                    {**d, key: 0.0 if key == "clearance_mm" else 1.01 * value}
                )
            )

    def test_decision_reselection(self):
        from scripts import check_clearance as audit
        from scripts.check_board import match

        self.assertEqual(len(score.NO_TEST), 27)
        self.assertEqual(sorted(score.WITH_TEST), audit.COMPARISONS["other_bits"][1])
        keys = [f"{i:03d}" for i in range(24)]
        rng = np.random.default_rng(801)
        d, r = [], []
        for k in keys:
            for g in ("known", "rail"):
                for tag in audit.roster(audit.RULES):
                    d.append(
                        {
                            "case": k,
                            "group": g,
                            "rule": tag,
                            "worst_mm": float(rng.uniform(1, 20)),
                            "mean_mm": float(rng.uniform(0.1, 1)),
                        }
                    )
            for s in audit.SURFACES:
                for tag in audit.roster(("bit", "prior")):
                    r.append(
                        {
                            "case": k,
                            "surface": s,
                            "rule": tag,
                            **{
                                name: float(rng.uniform())
                                for name in (
                                    "position_mm",
                                    "change_mm",
                                    "edge_mm",
                                    "brier",
                                )
                            },
                        }
                    )
        failed = {
            "phase": "test",
            "surface": "plane",
            "accel_m_s2": 0.0,
            "depth_mm": 1.1,
            "tracking_mm": 1.0,
            "clearance_mm": 5.0,
            "peak_N": 2.0,
        }
        q = score.verdict(keys, d, r, [failed], False)
        raw = (
            {(i["case"], i["group"], i["rule"]): i for i in d},
            {(i["case"], i["surface"], i["rule"]): i for i in r},
            {("test", "000", "plane"): False},
        )
        w = np.random.default_rng(78221).multinomial(24, [1 / 24] * 24, 20000) / 24
        for group in ("known", "rail"):
            check = audit.summary(raw, keys, group, w)
            match(q[group], check)
            for v in check.values():
                self.assertEqual(sum(v["selections"].values()), 20000)
                self.assertEqual(v["checks"]["integrity"], group == "rail")
