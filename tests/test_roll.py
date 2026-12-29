"""Independent roll search, signed replay and adversarial observation checks."""

from __future__ import annotations

import json
import math
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.metrics import trigger
from experiments.regrasp import camera, evaluate, forecast, models
from forge.equilibrium import NumericalFailure, Settings, solve
from forge.roll import Profile, select, station
from forge.sources import ROOT
from forge.world import Trial


def example(frames=80):
    n = 11
    paths = [list(range(7)), [3, 7, 8], [4, 9, 10]]
    y = np.zeros((frames, n, 3))
    u = np.linspace(0, np.pi * 2, frames)
    y[:, :7, 0] = np.arange(7) * 0.08
    y[:, :7, 2] = 0.2 + 0.023 * np.sin(np.arange(7) * 0.65)
    y[:, [7, 8, 9, 10], 0] = [0.25, 0.26, 0.32, 0.31]
    y[:, [7, 8, 9, 10], 1] = [0.06, 0.12, -0.05, -0.11]
    y[:, [7, 8, 9, 10], 2] = [0.23, 0.22, 0.21, 0.19]
    y[:, 1, 1] = 0.09 * np.sin(u)
    y[:, 1, 2] += 0.02 * (1 - np.cos(u))
    return Trial.measured(paths, [1, 5, 6], y), y


class Analytic(unittest.TestCase):
    def test_interior_maximum(self):
        p = Profile(np.array([1.0, 1.0]), np.array([1.0, 0.0]), np.zeros(2), 50)
        r = p.regrets(-0.4, 0.4)
        self.assertEqual(r[0], 1.0)
        self.assertGreater(r[0], p.excess(0.4)[0])
        self.assertEqual(r[1], 0.0)

    def test_against_dense_grid(self):
        rng = np.random.default_rng(237)
        for lo, hi in [(-0.8, 0.2), (0.03, 0.03), (-0.6, -0.1), (0.1, 0.7)]:
            p = Profile(*rng.normal(size=(3, 38)), start=5)
            angles = np.linspace(lo, hi, 4001)[:, None]
            loss = p.c + np.cos(angles) * p.a + np.sin(angles) * p.b
            grid = np.max(loss - loss.min(axis=1, keepdims=True), axis=0)
            upper = p.regrets(lo, hi)
            self.assertLess((grid - upper).max(), 1e-12)
            self.assertLess((upper - grid).max(), 1e-7)

    def test_no_measurement_when_uninformative(self):
        profile = Profile(np.ones(2), np.ones(2), np.array([-1.0, 1.0]), 50)
        for r in [0.0, 3.0]:
            p = profile.design(r)
            p["query"] = {"axis": [0.0, 1.0, 0.0], "origin": [0.0, 0.0, 0.0]}
            for key in ["sign", "optimized"]:
                result = camera.decisions(p, np.ones(3))[key]
                self.assertEqual(result[0], p["guard"]["index"])
                self.assertEqual(result[1], 0)

    def test_failure_is_not_an_observed_violation(self):
        roster = {n: {"groups": [n]} for n in ("BDLO1", "BDLO3")}
        rows = []
        for name in roster:
            rows.extend(
                camera.costs(
                    {"object": name, "clip": "000", "group": name},
                    None,
                    None,
                    None,
                    None,
                )
            )
        check = camera.compare(rows, roster)
        self.assertFalse(check["passed"])
        for r in check["stats"].values():
            self.assertEqual(r["exceeded"], 0)
            self.assertEqual(r["tested"], 0)

    def test_bisection_gap(self):
        p = Profile(np.array([125.0, 100.0]), np.zeros(2), np.array([120.0, -20.0]), 50)
        policy = p.design(50.0, half_angle=0.5, error_mm=2.0)
        self.assertIsNotNone(policy["optimized"])
        opt = policy["optimized"]
        self.assertLess(opt["bound_mm2"], policy["sign"]["bound_mm2"])
        # Regrets cross at q=-25r/140, with value 2·140/r.
        self.assertAlmostEqual(opt["threshold_mm"], -25.0 * 50 / 140, delta=1e-4)
        self.assertLessEqual(
            abs(opt["bound_mm2"] - 2.0 * 140 / 50), policy["precision_mm2"] + 1e-10
        )
        self.assertIsNone(p.design(3.0)["optimized"])
        self.assertIsNone(p.design(0.0)["optimized"])
        with self.assertRaises(ValueError):
            select(policy, "optimized", 1)
        with self.assertRaises(ValueError):
            p.design(5.0, half_angle=1.75)


class Loaded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/beam.mk"], cwd=ROOT, capture_output=True, check=True
        )

    def test_probe_geometry_and_one_bit_bounds(self):
        t, y = example()
        vertex, goal = trigger(t)
        x = solve(t)[0]
        plan = station(t, x, vertex, goal)
        self.assertEqual(plan, json.loads(camera.commit(t, x).tobytes()))
        for z in np.linspace(-models.ANGLE, models.ANGLE, 17):
            true = solve(t, Settings(roll_left=z, roll_right=z))[0]
            axis = np.asarray(plan["query"]["axis"])
            projection = 1000 * (true[49, vertex] - x[49, vertex]) @ axis
            self.assertAlmostEqual(
                projection, plan["radius_mm"] * math.sin(z), places=9
            )
            losses = (1e6 * (true[50:, vertex] - goal) ** 2).sum(1)
            for noise in (-0.003, 0.0, 0.003):
                policy = camera.decisions(plan, true[49, vertex] + noise * axis)
                for index, _, bound in policy.values():
                    self.assertLessEqual(
                        losses[index - 50] - losses.min(), bound + 1.0e-7
                    )
        raw = camera.commit(t, x)
        a = camera.costs({}, t, x, raw, y)
        y[50:] += np.random.default_rng(7).normal(0.0, 0.1, y[50:].shape)
        b = camera.costs({}, t, x, raw, y)
        self.assertEqual([z["frame"] for z in a], [z["frame"] for z in b])
        with self.assertRaises(AssertionError):
            camera.costs({}, t, x, raw[:-1], y)

    def test_swapped_signs_fail_even_with_correct_distances(self):
        t, y = example()
        x, trace = solve(t)
        payload = {"loaded": x, "trace": trace}
        for sign, code in [(-1, "twist_plus"), (1, "twist_minus")]:
            v = sign * models.ANGLE
            payload[code] = solve(t, Settings(roll_left=v, roll_right=v))[0]
        with self.assertRaises(AssertionError):
            evaluate.diagnostic(t, payload, y, {})

    def test_one_method_rejection(self):
        t, y = example()
        with patch.object(
            models, "solve", side_effect=NumericalFailure("antiparallel")
        ):
            x, tr = models.simulate(t)
        out = {"loaded": x, "rigid": y}
        self.assertEqual(
            forecast.validate(t, out, ["loaded", "rigid"]), {"loaded": "unstable"}
        )
        self.assertEqual(set(out), {"rigid"})
        self.assertEqual(tr.shape, (len(y), 6))
        with (
            patch.object(models, "solve", side_effect=ValueError("invalid input")),
            self.assertRaisesRegex(ValueError, "invalid input"),
        ):
            models.simulate(t)

    def test_harmonic_control_at_rest(self):
        t, y = example()
        frozen = models.still(t)
        ell = models.metric(t) * 1.17
        lift = models.harmonic(t, ell)
        with patch.object(models, "DIFFERENCES", ("lift",)):
            out = models.diff_predict(frozen, ell, (lift, {}))
        for mode in ("fixedframe_lift", "chord_lift"):
            self.assertGreater(np.abs(out[mode][2:] - y[1]).max(), 0.0001)
            self.assertLess(np.abs(out[mode + "_raw"][2:] - y[1]).max(), 1e-12)
            self.assertLess(np.abs(out[mode + "_loaded"][2:] - y[1]).max(), 1e-12)
