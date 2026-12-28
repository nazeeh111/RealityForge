import unittest
from dataclasses import replace

import numpy as np

from benchmarks.metrics import decision, failure, score
from benchmarks.audit import overlaps
from benchmarks.io import roster
from forge.sources import TEST, decode
from forge.world import Trial
from forge.planning import robust_probe, best_probe
from forge.learn import ShapePrior


def simple():
    s = np.arange(60)[:, None, None]
    data = (
        np.array([[0.0, 0.0, 0.2], [0.1, 0, 0.15], [0.2, 0, 0.2]])
        + np.sin(s * 0.02) * 0.03
    )
    return Trial.measured([[0, 1, 2]], [0, 2], data), data


class Causality(unittest.TestCase):
    def test_no_outcomes(self):
        a, data = simple()
        orig = a.to_dict()
        data[2:, 1] = np.nan
        b = Trial.measured(a.chains, a.fixed, data)
        self.assertEqual(orig, b.to_dict())
        data[:] = 31
        self.assertEqual(orig, a.to_dict())
        corrupt = a.to_dict()
        corrupt["driver"][20][1][2] = 0.18
        with self.assertRaises(ValueError):
            Trial.parse(corrupt)

    def test_activation_only_for_simulation(self):
        a, x = simple()
        a.driver[10:, 1, 0] = 1
        a.driver[10:, 1, 1:] = x[10:, 1]
        with self.assertRaisesRegex(ValueError, "fixed grip"):
            score(a, x, x)

    def test_mask_and_prior(self):
        t, x = simple()
        prior = ShapePrior.fit([t], [x])
        hidden = x[1].copy()
        hidden[1] = np.nan
        samples = prior.sample(hidden, t.frame)
        self.assertTrue(np.isfinite(samples).all())
        self.assertGreater(np.std(samples[:, 1, 0]), 1.0e-5)
        np.testing.assert_array_equal(samples[:, 0], np.tile(x[1, 0], (4, 1)))
        observed = np.ones((2, 3), dtype=bool)
        observed[:, 1] = False
        u = replace(t, observed=observed)
        self.assertEqual(
            Trial.parse(u.to_dict()).to_dict()["observed"], observed.tolist()
        )
        doc = u.to_dict()
        doc["observed"][0][0] = False
        with self.assertRaises(ValueError):
            Trial.parse(doc)

    def test_metric_separation(self):
        t, x = simple()
        other = x.copy()
        other[2:, 1, 1] += 0.1
        # The schematic has no information about motion perpendicular to it.
        q = score(t, other, x, visual=True)
        self.assertEqual(q["xz_iou"], 1.0)
        self.assertAlmostEqual(q["mm"], 100.0)

    def test_overlap(self):
        _, x = simple()
        s = overlaps([x], [x.copy(), x[5:]])
        self.assertEqual(s[0]["fit"], 36)
        self.assertEqual(s[1]["previous_test"], 31)

    def test_opaque_pickle_rejected(self):
        with self.assertRaises(ValueError):
            decode(b"cbuiltins\nprint\n.", "DLO1")


class Statistics(unittest.TestCase):
    def setUp(self):
        self.names = list("abcdefg")
        self.pairs = [(s, str(i)) for s in self.names for i in range(3)]
        self.rows = [
            dict(object=o, clip=k, method=m, grip="ends", mm=v, trigger_mm=1.0)
            for o, k in self.pairs
            for m, v in (("trial", 8.0), ("a", 12.0), ("b", 13.0))
        ]

    def gate(self, rows):
        return decision(rows, self.names, "trial", ("a", "b"), self.pairs)

    def test_roster(self):
        d = roster()
        self.assertEqual(set(d), set(TEST))
        paths = [p for s in d.values() for p in s["targets"]]
        self.assertEqual(len(set(paths)), 169)
        self.assertEqual(sum("_mid_clamp/" in p for p in paths), 30)
        self.assertTrue(all(len(r["calibration"]) == 8 for r in d.values()))

    def test_missing(self):
        self.assertTrue(self.gate(self.rows)["passed"])
        with self.assertRaises(ValueError):
            self.gate(self.rows[3:])
        for key in ("mm", "trigger_mm"):
            with self.assertRaises(ValueError):
                self.gate(
                    [{k: v for k, v in self.rows[0].items() if k != key}]
                    + self.rows[1:]
                )
        self.rows[0].update(failure("bad"))
        self.assertFalse(self.gate(self.rows)["passed"])

    def test_reselection(self):
        for row in self.rows:
            if row["method"] == "a" and row["object"] == "a":
                row["mm"] = 25.0
        result = self.gate(self.rows)
        self.assertEqual(result["best"], "b")
        self.assertAlmostEqual(result["leave_out_mm"]["a"], 4.0)
        self.assertLess(result["ci"][0], result["gain_mm"])
        for row in self.rows:
            if row["method"] == "trial":
                row["trigger_mm"] = 4.0
        self.assertFalse(self.gate(self.rows)["passed"])

    def test_one_object_dominates(self):
        for row in self.rows:
            if row["method"] == "trial":
                row["mm"] = 13.0
            elif row["object"] == "a":
                row["mm"] = 100.0
        result = self.gate(self.rows)
        self.assertGreater(result["gain_mm"], 2.0)
        self.assertEqual(result["wins"], 1)
        self.assertFalse(result["passed"])

    def test_probe_exactness(self):
        rng = np.random.default_rng(505)
        for _ in range(12):
            c = rng.random((4, 5))
            w = np.ones(5) / 5
            x = rng.random((6, 5)) * 100
            self.assertAlmostEqual(
                robust_probe(w, c, x, 7, 0)[2], best_probe(w, c, x, 7)[2]
            )
            self.assertLessEqual(
                robust_probe(w, c, x, 7, 14)[2], best_probe(w, c, x, 7)[2] + 1e-10
            )
            self.assertAlmostEqual(robust_probe(w, c, x, 7, 200)[2], 0.0)
