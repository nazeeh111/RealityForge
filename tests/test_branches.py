"""Guard against observation leakage and compare the spatial normal system."""

import unittest
from dataclasses import replace

import numpy as np

from experiments.branches.data import fingerprints
from experiments.branches.fit import EDGE, RIDGE, SMOOTH, blocks
from experiments.branches.models import FAMILIES, Features, menu
from experiments.branches.sensor import compensate, fit_gain, harmonic
from experiments.branches.topology import Chart, measured, paths
from forge.world import edges
from scripts.branch_check import example


class TreeStudy(unittest.TestCase):
    def test_graph(self):
        for wire in (0, 1):
            chain, y = example(wire, 1)
            e = edges(chain)
            self.assertEqual(paths(e, len(y[0])), chain)
            c = Chart.build(measured(chain, y))
            np.testing.assert_allclose(c.decode.sum(1), 1)
            np.testing.assert_allclose(c.encode.sum(1), 1)
            self.assertListEqual(
                sorted(c.scored + c.observed_sites + c.raw.fixed),
                list(range(len(y[0]))),
            )
            np.testing.assert_allclose(
                c.lift(c.mesh.start[1] + np.zeros_like(c.encode @ c.affine))[1], y[1]
            )
            self.assertEqual(c.sites[:2], [4, 8])
            self.assertEqual(c.observed_sites[:2], [4, 8])
            if wire:
                flipped = Chart.build(measured([chain[0][::-1], *chain[1:]], y))
                self.assertEqual(flipped.mesh.to_dict(), c.mesh.to_dict())
            renamed = np.random.default_rng(1).permutation(len(y[0]))
            permute = [[int(renamed[v]) for v in p] for p in chain]
            self.assertEqual(paths(renamed[e], len(y[0])), permute)
            with self.assertRaises(ValueError):
                paths(e[:-1], len(y[0]))

    def test_segment_order_and_instability(self):
        chain, y = example(False, 0)
        x = edges(chain)
        # A free leaf listed first would replace a putative grip.
        alternative = paths(np.concatenate((x[12:18], x[4:12], x[:4], x[18:])), 25)
        self.assertNotEqual(set(alternative[0][:: len(alternative[0]) - 1]), {0, 12})
        # Reverse presentation without changing physical grips or camera target.
        c = Chart.build(measured(chain, y))
        r = Chart.build(measured([chain[0][::-1], *chain[1:]], y))
        np.testing.assert_allclose(c.affine, r.affine, atol=1e-12)
        self.assertEqual(c.observed_sites[:2], r.observed_sites[1::-1])
        near, y = example(True, 1)
        # Equal-length symmetric tips cannot be consistently labelled by length.
        path = near[-2]
        alt = near[-1]
        p = y[1, path] - y[1, path[0]]

        def ids(scale):
            noisy = y.copy()
            noisy[1, alt] = p * np.array([1.0, -1.0, 1.0]) * scale + y[1, 8]
            return Chart.build(measured(near, noisy)).observed_sites

        self.assertEqual(ids(1.0 + 1.0e-7)[-2:], ids(1.0 - 1.0e-7)[-1:-3:-1])

    def test_cross_controls(self):
        waves = list(menu("mixed"))
        self.assertEqual([u for _, u, _ in waves], [u for _, u, _ in menu("revision")])
        self.assertEqual([k for k, _, _ in waves], [k for k, _, _ in menu("point")])
        _chain, y = example(True, 1)
        z = y[:, ::-1]
        self.assertEqual(fingerprints(y), fingerprints(z))
        self.assertEqual(len(fingerprints(y)), len(y) - 14)

    def test_information_boundary(self):
        chains, y = example(True, 2, 16)
        t = measured(chains, y)
        f = Features.build(t)
        altered = y.copy()
        altered[2:, list(t.free)] += 0.13
        self.assertEqual(measured(chains, altered).to_dict(), t.to_dict())
        u = t.driver.copy()
        u[9:, 0, 1] += 0.062
        g = Features.build(replace(t, driver=u))
        self.assertTrue(np.array_equal(f.history[:9], g.history[:9]))
        for k in FAMILIES:
            np.testing.assert_allclose(
                f.bank[k][:9], g.bank[k][:9], atol=1.0e-12, rtol=0
            )
        p = np.zeros_like(f.base)
        gain = harmonic(f.chart.mesh.chains, 4)
        slot = f.chart.observed_sites[0]
        a = compensate(f, p, gain, 0, y[:-1, slot])
        v = y[:-1, slot].copy()
        v[7:, 1] += 0.04
        b = compensate(f, p, gain, 0, v)
        np.testing.assert_array_equal(a[:8], b[:8])
        self.assertGreater(abs(a[8] - b[8]).max(), 0.02)
        with self.assertRaises(ValueError):
            compensate(f, p, gain, 0, y[:, slot])
        with self.assertRaises(ValueError):
            compensate(f, p, gain, 0, y[:-1, slot], lag=0)

    def test_closed_form(self):
        rng = np.random.default_rng(808)
        p = rng.normal(size=(8, 4, 3, 2)) * 0.03
        y = rng.normal(size=(8, 4, 3)) * 0.02
        edge = [(0, 1), (1, 2), (1, 3)]
        prior = np.array([0.25, 0.75])
        q = np.ones(8) / 8
        *_, gram, rhs = blocks(p, y, q, edge)
        w = np.linalg.solve(gram, (rhs + RIDGE * prior).ravel()).reshape(4, 2)

        def loss(w):
            err = np.einsum("tncm,nm->tnc", p, w) - y
            val = (err**2).sum() / 8 + RIDGE * ((w - prior) ** 2).sum()
            for i, j in edge:
                val += EDGE * ((err[:, i] - err[:, j]) ** 2).sum() / 8
                val += SMOOTH * ((w[i] - w[j]) ** 2).sum()
            return val

        for i in range(8):
            h = np.eye(8)[i].reshape(4, 2) * 1.0e-5
            self.assertAlmostEqual(loss(w + h), loss(w - h), places=14)
            self.assertLess(loss(w), loss(w + h))

    def test_harmonic_prior(self):
        chain, y = example(False, 0)
        c = Chart.build(measured(chain, y))
        grid = c.mesh.chains
        h = harmonic(grid, 4)
        a = fit_gain(grid, 4, [np.zeros_like(c.encode @ y)] * 3)
        np.testing.assert_allclose(a[:3], h, atol=1.0e-15)
        u = h[0].reshape(-1, 3)[:, 0]
        self.assertAlmostEqual(u[4], 1.0)
        self.assertAlmostEqual(u[0], 0.0)
        self.assertAlmostEqual(u[12], 0.0)
        self.assertAlmostEqual(u[8], 0.5)
        np.testing.assert_allclose(u[13:17], 1.0)
