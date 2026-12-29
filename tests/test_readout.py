"""Computation of expected input noise. No perturbation is a real sensor trace."""

import unittest
from dataclasses import replace

import numpy as np

from benchmarks.io import read
from experiments.sweep.packet import Filter, Plan, training
from forge.readout import covariance, fit_family
from forge.scan import program
from forge.sources import ROOT


class Noise(unittest.TestCase):
    def test_all_impulses(self):
        sizes = [11, 19]
        # Sum each independent impulse's outer products, including rows
        # with missing history. Cross terms between adjacent differences
        # would be lost by treating regression features as independent.
        for phase in range(3):
            age, idx = Plan((0, 1, 2)).phase(phase)
            q = covariance(age, sizes)
            numerical = np.zeros_like(q)
            for length in sizes:
                for tick in range(2, length):
                    for point in range(3):
                        for axis in range(3):
                            x = np.zeros((length, 3, 3))
                            x[tick, point, axis] = 1.0
                            design, _ = training([x], age, idx)
                            numerical += design.T @ design
            np.testing.assert_allclose(
                numerical / sum(n - 2 for n in sizes), q, atol=1.0e-12
            )
            self.assertGreaterEqual(np.linalg.eigvalsh(q).min(), -1.0e-10)
            self.assertLess(q[9, 18], 0)

    def test_sensor_units(self):
        d = read(ROOT / "web/scan.json")
        for sd in [0, 3.5, 100]:
            d["scan"]["sensor_sd_mm"] = sd
            program(d)
        for sd in [-1, 101, "3", float("nan"), True, None]:
            d["scan"]["sensor_sd_mm"] = sd
            with self.assertRaisesRegex(ValueError, "standard deviation"):
                program(d)

    def test_shrinkage(self):
        t, g = program(read(ROOT / "web/scan.json"))
        trials = [replace(t, driver=t.driver[:m]) for m in (44, 83, 113)]
        rng = np.random.default_rng(3743)
        errors = [
            rng.normal(0.0, 0.013, (len(z.driver), len(t.start[0]), 3)) for z in trials
        ]
        for e in errors:
            e[:2] = 0.0
        gains = fit_family(trials, errors, g.rest, [0.0, 0.005, 0.03])
        locked = Filter.fit(t, errors, g.plan, g.rest)
        np.testing.assert_allclose(
            gains[0.0].coef, locked.coef, rtol=1.0e-13, atol=1.0e-13
        )
        for j in range(g.plan.k):
            q = covariance(g.plan.phase(j)[0], [len(e) for e in errors])
            b = [z.coef[j] for z in gains.values()]
            cost = [np.trace(m.T @ q @ m) for m in b]
            self.assertTrue(cost[0] > cost[1] > cost[2])
        with self.assertRaises(ValueError):
            fit_family(trials, errors, g.rest, [float("nan")])
        with self.assertRaises(ValueError):
            fit_family(trials, errors, g.rest, [-0.002])


if __name__ == "__main__":
    unittest.main()
