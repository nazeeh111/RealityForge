"""Bounds that do not trust the optimizing program."""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from copy import deepcopy

import numpy as np

from forge import witness as w
from forge.sources import ROOT
from scripts.check_witness import minimize


def errors(x):
    n, m, axes, _ = x.shape
    assert axes == 3
    return w.Residuals.from_paths(
        np.zeros((n, m, 3)), np.moveaxis(x / 1000.0, -1, 0), np.zeros((n, m, 4))
    )


class Witness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for spec in [[], ["-f", "native/witness.mk"]]:
            subprocess.run(
                ["make", *spec], cwd=ROOT, check=True, stdout=subprocess.DEVNULL
            )

    def test_translation_and_timing(self):
        # A whole-clip offset is allowed, including one much larger than the
        # supplied tolerance. Changes to the two dropped samples do not count.
        r = np.empty((9, 3, 3, 1))
        r[:] = np.array([13.333, -4.0, 1000.0])[:, None]
        r[:2] = 10000.0
        data = errors(r)
        report = w.diagnose(data, 1000)
        self.assertEqual(report["samples"], 21)
        self.assertEqual(report["full"]["upper_um"], 1)
        self.assertEqual(report["without"], [])
        self.assertEqual(report["time_proofs"], [])
        self.assertEqual(
            report["registration"]["shift_numerator"],
            [-26666000000, 8000000000, -2000000000000],
        )

    def test_one_bad_track(self):
        r = np.zeros((17, 4, 3, 2))
        r[5, 2, 1, :] = 120
        data = errors(r)
        d = w.diagnose(data, 5000)
        self.assertEqual(d["full"]["lower_um"], 59999)
        self.assertEqual(d["burst_frames"], 1)
        self.assertEqual(
            [q["drop"] for q in d["without"] if q["upper_um"] <= 5000], [2]
        )
        # No other possible single removal can beat the proof.
        for i in range(4):
            if i != 2:
                self.assertGreater(w.optimize(data, i)["lower_um"], 5000)

    def test_incompatible_mixtures(self):
        # Every single position is attainable. Point 1 requires opposite
        # weights at two times. With a translation the exact radius is 5 mm.
        x = np.zeros((11, 2, 3, 2))
        x[3, 1, 0, 0] = 20
        x[7, 1, 0, 1] = 20
        data = errors(x)
        ans = w.diagnose(data, 1000)
        self.assertLessEqual(abs(ans["full"]["upper_um"] - 5000), 2)
        self.assertLessEqual(abs(ans["full"]["lower_um"] - 5000), 2)
        self.assertEqual(ans["full"]["weights"], [500000, 500000])
        self.assertGreaterEqual(len(ans["full"]["terms"]), 2)
        self.assertEqual(ans["burst_frames"], 1)
        # Removing either conflicting instant does allow a fit.
        for tick in (3, 7):
            modified = x.copy()
            modified[tick] = 0
            self.assertLess(w.optimize(errors(modified))["upper_um"], 1000)

    def test_two_contradictions(self):
        x = np.zeros((22, 3, 3, 1))
        x[4, 0, 0] = 32
        x[19, 1, 1] = -27
        data = errors(x)
        ans = w.diagnose(data, 5000)
        self.assertEqual(ans["burst_frames"], 16)
        self.assertTrue(all(c["lower_um"] > 5000 for c in ans["without"]))
        # Try every shorter contiguous segment on the actual unrounded values.
        for a in range(2, 22):
            for b in range(a, min(a + 15, 22)):
                kept = x[2:][(np.arange(2, 22) < a) | (np.arange(2, 22) > b)]
                self.assertGreater(np.ptp(kept, axis=(0, 1)).max() / 2, 5)

    def test_independent_convex_program(self):
        rng = np.random.default_rng(1893)
        for k in [1, 2, 4, 7, 13]:
            x = rng.normal(size=(13, 5, 3, k)) * 18
            v = minimize(x[2:].reshape(-1, 3, k))
            data = errors(x)
            doc = w.optimize(data)
            self.assertLessEqual(doc["lower_um"], v * 1000)
            self.assertGreaterEqual(doc["upper_um"], v * 1000)
            self.assertLessEqual(doc["upper_um"] - doc["lower_um"], 5)
            if k > 1:
                x[..., 0] = x[..., 1]
                self.assertLessEqual(
                    w.optimize(errors(x))["lower_um"], w.optimize(errors(x))["upper_um"]
                )

    def test_invalid_inputs(self):
        data = errors(np.zeros((3, 1, 3, 1)))
        rec = w.optimize(data)
        for key, value in [
            ("weights", [w.D - 1]),
            ("terms", [[0, 1, 0, w.D]]),
            ("terms", [[0, 0, 0, 0]]),
            ("drop", 0),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                w.check_solution(data, {**rec, key: value})
        with self.assertRaises(ValueError):
            w.diagnose(data, True)
        with self.assertRaises(ValueError):
            errors(np.full((10, 1, 3, 1), float("nan")))

    @unittest.skipUnless(shutil.which("node"), "Check browser and native consistency")
    def test_web_evidence(self):
        case = json.loads(
            subprocess.check_output(
                ["node", "tests/witness.cjs", "web/example.json", "-"], cwd=ROOT
            )
        )
        data = w.verify(case)
        self.assertEqual(case["report"], w.diagnose(data, 5000))
        # P5 in the branching example is inferred. Its hidden starting
        # observation is deliberately excluded from the measurement checks.
        self.assertFalse(case["session"]["trial"]["observed"][0][5])
        hidden = deepcopy(case)
        hidden["session"]["observation"][0][5][1] += 0.01
        w.verify(hidden)
        measured = json.loads(
            subprocess.check_output(
                ["node", "tests/witness.cjs", "web/fixture.json", "-"], cwd=ROOT
            )
        )
        self.assertTrue(measured["session"]["trial"]["observed"][0][5])
        w.verify(measured)
        for a in ["terms", "weights", "tick", "drop", "shift", "start", "grip", "span"]:
            change = deepcopy(measured if a == "start" else case)
            r = change["report"]
            obs = change["session"]["observation"]
            if a == "terms":
                r["full"]["terms"][0][3] += 1
            if a == "weights":
                r["full"]["weights"][-1] += 1
            if a == "tick":
                r["time_proofs"][1][0][0] = -1
            if a == "drop":
                r["without"].pop()
            if a == "shift":
                r["registration"]["shift_numerator"][0] += 1
            if a == "start":
                obs[0][5][1] += 0.01
            if a == "grip":
                obs[32][0][1] += 0.01
            if a == "span":
                r["burst_frames"] += 1
            with self.subTest(change=a), self.assertRaises(ValueError):
                w.verify(change)
