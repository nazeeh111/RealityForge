"""Independent quadratic subproblems and invariances of the loaded solver."""

import subprocess
import unittest
from dataclasses import replace

import numpy as np

from experiments.regrasp.evaluate import twist_oracle
from experiments.regrasp.response import local_maps
from forge.equilibrium import Settings, lengths, solve, uncertainty
from forge.partial import Paired, mask
from forge.sources import ROOT, layout
from forge.world import Trial


def example(name="BDLO1", frames=42, phase=0.0):
    paths, grips, n = layout(name, True)
    z = np.arange(n)
    p = np.column_stack(
        [
            0.063 * z + 0.006 * np.sin(1.2 * z),
            0.03 * np.sin(0.5 * z),
            0.21 + 0.042 * np.cos(0.55 * z),
        ]
    )
    for branch, (i, *arm) in enumerate(paths[1:]):
        for j, k in enumerate(arm, 1):
            p[k] = p[i] + np.array(
                [0.002 * j**2, (-1) ** branch * 0.045 * j, -0.012 * (j + 1)]
            )
    x = np.broadcast_to(p, (frames, n, 3)).copy()
    time = np.arange(frames)[:, None] / 13 + phase
    x[:, :, 2] += 0.036 * np.sin(z * 0.44 + time)
    x[:, :, 1] += 0.04 * np.sin(z * 0.32 + time * 0.8)
    x[:, :, 0] += 0.026 * np.cos(z * 0.09 - time)
    return Trial.measured(paths, grips, x), x


def reference_step(t, frame, ref, ell, opt):
    """Solve displacement and boundary rows by least squares, with no
    factorization, shared matrix construction or code from the native kernel.
    """
    a, b, c = t.fixed
    p = t.start[1, a : c + 1]
    d = np.diff(p, axis=0)
    targets = ell[a:]
    h = targets / targets.mean()
    gradient = np.diff(np.eye(len(p)), axis=0)
    curvature = (
        np.diff(gradient / h[:, None], axis=0)
        / np.sqrt(0.5 * (h[1:] + h[:-1]))[:, None]
    )
    bend = curvature @ (ref[a:] - p)
    left = np.sqrt(opt.socket) * gradient[:1] / h[0]
    s = np.r_[0.0, np.linalg.norm(d[:-1], axis=1).cumsum()]
    s = s / s[-1]
    s = s * s * (3 - 2 * s)
    fixed = [0, b - a, c - a]
    delta = t.driver[frame, t.fixed, 1:] - p[fixed]
    u = np.vstack([(1 - s[:, None]) * delta[0] + s[:, None] * delta[1], delta[2]])
    weights = np.sqrt(opt.stretch / h)[:, None]
    design = np.vstack([curvature, left, weights * gradient])
    value = []
    for _ in range(opt.iterations + 1):
        edge = d + gradient @ u
        residual = (
            targets[:, None] * edge / np.linalg.norm(edge, axis=1, keepdims=True) - d
        )
        target = np.vstack([bend, np.zeros((1, 3)), weights * residual])
        value.append(0.5 * np.square(design @ u - target).sum())
        rhs = target - design[:, fixed] @ delta
        result = (p + u).copy()
        u[1:-2] = np.linalg.lstsq(design[:, 1:-2], rhs, rcond=None)[0]
    return result, value


class Equilibrium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/beam.mk"], cwd=ROOT, check=True, capture_output=True
        )

    def test_subproblems_and_objective(self):
        for name in ("BDLO1", "BDLO3"):
            t, y = example(name)
            a, _b, c = t.fixed
            q = y[12, : c + 1]
            ell = lengths(t) * np.linspace(0.88, 1.13, c)
            for settings in (
                Settings(),
                Settings(stretch=0, socket=0),
                Settings(iterations=0),
                Settings(iterations=1, stretch=123, socket=2),
            ):
                x, trace = solve(t, settings, metric=ell, reference=q)
                for step in (2, 25, len(x) - 1):
                    expected, path = reference_step(t, step, q, ell, settings)
                    np.testing.assert_allclose(
                        x[step, a : c + 1], expected, rtol=0, atol=4e-13
                    )
                    np.testing.assert_allclose(
                        trace[step, :2], [path[0], path[-1]], rtol=0, atol=5e-14
                    )
                    self.assertTrue((np.diff(path) <= 1.0e-12).all())
                self.assertLess(trace[:, 5].max(), 1.0e-11)
                np.testing.assert_array_equal(x[:, t.fixed], y[:, t.fixed])
                np.testing.assert_array_equal(x[:2], t.start)

    def test_exact_common_translation_and_no_history(self):
        t, y = example()
        x = y[1] + (y[:, 0:1] - y[1, 0:1])
        z = Trial.measured(t.chains, t.fixed, x)
        np.testing.assert_allclose(solve(z)[0], x, rtol=0, atol=2.0e-13)
        expected = solve(t)[0]
        scrambled = np.r_[0, 1, np.arange(2, len(y))[::-1]]
        u = replace(t, driver=t.driver[scrambled])
        np.testing.assert_allclose(
            solve(u)[0], expected[scrambled], rtol=0, atol=1.0e-13
        )
        q = y.copy()
        q[0, t.free] += 0.18
        q[2:, t.free] -= 0.9
        altered = Trial.measured(t.chains, t.fixed, q)
        np.testing.assert_array_equal(solve(altered)[0][2:], expected[2:])

    def test_global_change_of_coordinates(self):
        t, y = example("BDLO3")
        rot = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))[0]
        self.assertGreater(np.linalg.det(rot), 0)
        h = np.array([0.8, -0.2, 0.5])
        v = Trial.measured(t.chains, t.fixed, y @ rot + h)
        np.testing.assert_allclose(
            solve(t)[0] @ rot + h, solve(v)[0], rtol=0, atol=3e-13
        )

    def test_twist_radius_and_best_possible_rollback(self):
        t, y = example()
        x = solve(t)[0]
        for half in (0.2, 0.7, np.pi):
            radii = uncertainty(t, x, half)
            for signs in ((-1, -1), (1, 1), (1, -1)):
                other = solve(
                    t, Settings(roll_left=signs[0] * half, roll_right=signs[1] * half)
                )[0]
                gap = np.linalg.norm(x - other, axis=2)
                if signs[0] == signs[1]:
                    np.testing.assert_allclose(gap, radii, rtol=0, atol=1.0e-12)
                else:
                    self.assertLessEqual((gap - radii).max(), 1.0e-12)
                self.assertLess(twist_oracle(t, x, other, half), 1e-8)
        self.assertGreater(twist_oracle(t, x, y, np.pi), 0.0)
        self.assertGreaterEqual(
            twist_oracle(t, x, y, 0.3), twist_oracle(t, x, y, np.pi)
        )
        for i, *arm in t.chains[1:]:
            vec = x[:, arm] - x[:, i : i + 1]
            gram = vec @ vec.swapaxes(-1, -2)
            np.testing.assert_allclose(
                gram[2:], np.broadcast_to(gram[1], gram[2:].shape), atol=1e-11
            )

    def test_inadmissible(self):
        t, y = example()
        with self.assertRaises(ValueError):
            solve(t, Settings(stretch=-1))
        with self.assertRaises(ValueError):
            solve(t, Settings(iterations=121))
        with self.assertRaises(ValueError):
            solve(t, metric=np.zeros_like(lengths(t)))
        with self.assertRaises(ValueError):
            solve(Trial.measured(t.chains, [0, 1, 11, 12], y))
        with self.assertRaises(ValueError):
            solve(Trial.measured(t.chains, [4, 11, 12], y))
        y[1, 3] = y[1, 2]
        with self.assertRaises(ValueError):
            solve(Trial.measured(t.chains, t.fixed, y))

    def test_local_response_orders(self):
        t, y = example()
        errors = []
        for scale in (0.01, 0.005):
            u = Trial.measured(t.chains, t.fixed, y[1] + scale * (y - y[1]))
            full = solve(u)[0]
            a = local_maps(u, eps=1e-5)
            errors.append(
                [np.linalg.norm(a[k] - full) for k in ("jacobian", "quadratic")]
            )
        ratio = np.divide(*errors)
        self.assertTrue(3.7 < ratio[0] < 4.3, ratio)
        self.assertTrue(7.0 < ratio[1] < 9.0, ratio)


class Concealed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ts, ys = zip(*(example(phase=0.43 * j) for j in range(8)), strict=True)
        cls.prior = Paired.fit(ts, ys)

    def test_no_truth_and_exact_first_two_moments(self):
        t, _ = example()
        u = mask(t, 6)
        self.assertFalse(u.start[:, 6].any())
        p = self.prior.condition(u)
        q = p.points().reshape(12, 6)
        np.testing.assert_allclose(q.mean(0), p.mean.ravel(), atol=1.0e-11)
        np.testing.assert_allclose(np.cov(q.T, bias=True), p.cov, rtol=0, atol=1.0e-16)
        changed = u.start.copy()
        changed[:, 6] = 2.0
        v = self.prior.condition(replace(u, start=changed))
        np.testing.assert_array_equal(p.mean, v.mean)
        rebuilt = p.trial(u)
        self.assertFalse(rebuilt.observed[:, 6].any())
        np.testing.assert_array_equal(rebuilt.start[u.observed], t.start[u.observed])

    def test_axis_and_rank_one_update(self):
        t, _ = example("BDLO1")
        p = self.prior.condition(mask(t, 6))
        v, gain = p.proposal()
        new, normalized = p.update(v, p.mean[1] @ v)
        self.assertAlmostEqual(normalized, 0.0)
        self.assertAlmostEqual(np.trace(p.cov) - np.trace(new.cov), gain, places=14)
        z = np.random.default_rng(6).normal(size=(300, 3))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        other = np.linalg.norm(z @ p.cov[3:], axis=1) ** 2 / (
            (z @ p.cov[3:, 3:] * z).sum(1) + 0.002**2
        )
        self.assertGreaterEqual(gain + 1.0e-16, other.max())
        shifted, _ = p.update(-v, -p.mean[1] @ v - 0.01)
        positive, _ = p.update(v, p.mean[1] @ v + 0.01)
        np.testing.assert_allclose(shifted.mean, positive.mean)
        self.assertGreaterEqual(np.linalg.eigvalsh(positive.cov).min(), 0)
        with self.assertRaises(ValueError):
            p.update(2 * v, 0.0)
        for j in [0, 2, 11, 12]:
            with self.assertRaises(ValueError):
                mask(t, j)
