"""Test the optional native batch projector and the simulated calibration."""

import unittest
from dataclasses import replace

import numpy as np

from benchmarks.io import read
from experiments.sweep.evaluate import metric
from experiments.sweep.packet import Filter, Plan, scored
from forge.projection import project
from forge.readout import fit_family, stationary_sd
from forge.scan import program
from forge.sources import ROOT
from scripts.matched import Projector, estimate, evaluate, noise


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.gain = program(read(ROOT / "web/scan.json"))

    def test_stationary(self):
        rng = np.random.default_rng(18)
        y = rng.normal(size=(10000, 3)) * 0.003
        offset = [1.0, 2.0, 3.0]
        self.assertAlmostEqual(stationary_sd(y), stationary_sd(y + offset), places=12)
        self.assertAlmostEqual(stationary_sd(y), 0.003, delta=0.0001)
        for bad in [y[:15], y[:, :2], y + 200, y * np.nan]:
            with self.assertRaises(ValueError):
                stationary_sd(bad)

    def test_noise_streams(self):
        ref = noise("DLO2", "001", 0, (80, 12, 3))
        self.assertAlmostEqual(estimate("DLO2", 0), estimate("DLO2", 0))
        for specimen, key, draw in [
            ("BDLO5", "001", 0),
            ("DLO2", "001", 1),
            ("DLO2", "002", 0),
        ]:
            compare = noise(specimen, key, draw, ref.shape)
            self.assertFalse(np.array_equal(ref, compare))
        y = noise("DLO2", "001", 0, (38, 12, 3))
        np.testing.assert_array_equal(y, ref[:38])

    def test_extra_schedules(self):
        t = self.t
        ids = self.gain.plan.order
        prefix = replace(t, driver=t.driver[:80])
        e = np.random.default_rng(12).normal(size=(80, len(t.start[0]), 3)) * 0.02
        e[:2] = 0
        for plan in [
            Plan(ids, "burst"),
            Plan((ids[0],), "static"),
            Plan((ids[1],) * len(ids), "static"),
        ]:
            gl = fit_family([prefix], [e], self.gain.rest, [0.0, 0.003], plan=plan)
            np.testing.assert_allclose(
                gl[0.0].coef,
                Filter.fit(t, [e], plan, self.gain.rest).coef,
                rtol=1e-11,
                atol=1e-12,
            )
            self.assertGreater(abs(gl[0.0].coef - gl[0.003].coef).max(), 0.00001)

    def test_two_losses(self):
        t = self.t
        mask = scored(t)
        y = np.repeat(t.start[1:2], len(t.driver), axis=0)
        y[:2] = t.start
        z = y[:, mask].copy()
        z[2:] += np.random.default_rng(21).normal(size=z[2:].shape) * 0.01
        original = metric(t, y, z)
        np.testing.assert_allclose(
            evaluate(z, y[:, mask]), [original["mm"], original["response_mm"]]
        )

    @unittest.skipUnless((ROOT / "build/batch.so").is_file(), "make -f native/batch.mk")
    def test_batch(self):
        t, g = self.t, self.gain
        p = Projector(t, g.rest)
        y = np.repeat(t.start[1:2], len(t.driver), axis=0)
        y[179:] += np.random.default_rng(43).normal(size=y[179:].shape) * 0.02
        original = project(y, t, g.rest)
        y[90:103] = 0  # coincident points
        z = p.apply(y.copy())
        np.testing.assert_allclose(z, project(y, t, g.rest), rtol=0, atol=1e-12)
        np.testing.assert_allclose(z[104:], original[104:], rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            p.apply(y[:-1])
        with self.assertRaises(ValueError):
            Projector(t, -g.rest).apply(y.copy())


if __name__ == "__main__":
    unittest.main()
