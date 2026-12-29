"""Independent dense residual checks for the planar contact and bending laws."""

import subprocess
import unittest
from dataclasses import replace

import numpy as np

from experiments.board import metrics, spring
from forge import lead
from forge.planar import Law, Trial, solve
from forge.sources import ROOT


def sample(frames=17, points=16):
    z = np.linspace(0.0, 1.0, points)
    pose = np.stack(
        [
            np.stack(
                (
                    0.14 + 0.6 * z + 0.03 * np.sin(z * 4.0 + i),
                    0.25 + 0.19 * i + 0.07 * np.sin(z * (i + 3)),
                ),
                axis=1,
            )
            for i in range(4)
        ]
    )
    t = np.arange(frames)[:, None, None]
    x = np.broadcast_to(pose, (frames, *pose.shape)).copy()
    x[..., 0] += 0.05 * np.sin(0.21 * t) * z + 0.02 * np.cos(0.14 * t)
    x[..., 1] += 0.04 * np.sin(0.64 * t) * (1 - z) + 0.015 * np.sin(0.11 * t)
    turn = np.zeros((frames, 4, 2))
    turn[2:, :, 0] = 0.32 * np.sin(0.3 * t[2:, :, 0])
    turn[2:, :, 1] = -0.4 * np.sin(0.31 * t[2:, :, 0])
    return Trial.measured(x, turn), x


def principal(z):
    return np.arctan2(np.sin(z), np.cos(z))


def dense(t, c, settings):
    """No Cholesky or suffix sums. Form explicit weighted residuals and
    the full rectangular Jacobian including the exact end constraints.
    """
    x = t.start[1, c]
    n = len(x) - 1
    edge = np.diff(x, axis=0)
    target = np.linalg.norm(edge, axis=1)
    spacing = target.mean()
    length = target / spacing
    initial = np.arctan2(edge[:, 1], edge[:, 0])
    rest = settings.memory * principal(np.diff(initial))
    q = initial.copy()
    shape = x / spacing
    anchor = shape[1:-1].copy()
    F = np.arange(1, n)[:, None] / n
    closure = np.tril(np.ones((n - 1, n))) - F
    neighbor = np.diff(np.eye(n), axis=0)
    row = np.array([settings.hub, settings.plug]) ** 0.5
    S = np.sqrt(settings.stretch / n)
    out = [*t.start[:, c]]
    costs = []

    def residual(a, base, tip, direction, old):
        edges = length[:, None] * np.column_stack([np.cos(a), np.sin(a)])
        grad = np.column_stack([-edges[:, 1], edges[:, 0]])
        gap = base + edges.sum(0) - tip
        loc = base * (1 - F) + tip * F + closure @ edges
        b = principal(np.diff(a) - rest)
        g = principal(a[[0, -1]] - direction)
        diff = loc - old
        norm2 = (diff * diff).sum(1)
        r = np.sqrt(norm2)
        w = settings.rounding
        k = settings.drag
        if settings.law == "viscous":
            loss = 0.5 * k * norm2
            weights = np.full(n - 1, k)
        elif settings.law == "slide":
            loss = k * (np.sqrt(norm2 + w * w) - w)
            weights = k / np.sqrt(norm2 + w * w)
        else:
            loss = k * np.where(r < w, norm2 / (2 * w), r - 0.5 * w)
            weights = k / np.maximum(w, r)
        scale = np.sqrt(weights)[:, None]
        E = np.r_[b, g * row, gap * S]
        sq = 0.5 * (E @ E) + loss.sum()
        jac = np.einsum("ij,jk->ikj", closure * scale, grad).reshape(-1, n)
        J = np.vstack(
            [
                neighbor,
                row[:, None] * np.eye(n)[[0, -1]],
                S * grad.T,
                jac,
                np.sqrt(0.00001) * np.eye(n),
            ]
        )
        rhs = -np.concatenate([E, (diff * scale).ravel(), np.zeros(n)])
        return sq, J, rhs, loc

    drift = []
    for tick in range(2, len(t.ends)):
        base, tip = t.ends[tick, c] / spacing
        direction = initial[[0, -1]] + t.angle[tick, c]
        old = anchor if settings.law == "slider" else shape[1:-1]
        q = initial + settings.hold * principal(q - initial)
        e, j, b, loc = residual(q, base, tip, direction, old)
        first = e
        for _ in range(settings.iterations):
            delta = np.linalg.lstsq(j, b, rcond=None)[0]
            top = np.abs(delta).max()
            if top < 1.0e-8:
                break
            scale = min(1.0, settings.step / top)
            for _ in range(10):
                proposal = q + scale * delta
                trial = residual(proposal, base, tip, direction, old)
                if trial[0] < e:
                    q = proposal
                    e, j, b, loc = trial
                    break
                scale *= 0.5
            else:
                break
        shift = loc - old
        r = np.linalg.norm(shift, axis=1)
        if settings.law == "slider":
            step = np.maximum(0.0, r - settings.rounding)
            anchor = old + shift * (step / np.maximum(r, 1.0e-10))[:, None]
        else:
            step = r
        drift.append(step.mean() * spacing)
        shape = np.vstack([base, loc, tip])
        costs.append((first, e))
        out.append(shape * spacing)
    return np.stack(out), np.array(costs), drift


class PlanarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/planar.mk", "board"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )

    def test_dense(self):
        for size, iters, hold in ((4, 0, 0.0), (9, 1, 0.9), (16, 8, 1.0), (41, 1, 0.6)):
            t, _ = sample(8, size)
            for law in ("viscous", "slide", "slider"):
                with self.subTest(n=size, iters=iters, law=law):
                    config = Law(
                        law=law,
                        stretch=21.0,
                        hub=4.0,
                        plug=13.0,
                        drag=0.1,
                        memory=0.73,
                        hold=hold,
                        iterations=iters,
                        step=0.12,
                        rounding=0.32,
                    )
                    x, stat = solve(t, config)
                    y, cost, drift = dense(t, 1, config)
                    np.testing.assert_allclose(x[:, 1], y, rtol=0.0, atol=2.0e-8)
                    np.testing.assert_allclose(
                        stat[2:, 1, :2], cost, rtol=1.0e-6, atol=1.0e-7
                    )
                    np.testing.assert_allclose(
                        stat[2:, 1, 5], drift, rtol=0.0, atol=1.0e-8
                    )
                    np.testing.assert_array_equal(x[:2], t.start)
                    np.testing.assert_array_equal(x[:, :, [0, -1]], t.ends)
                    self.assertTrue(np.all(stat[:, :, 1] <= stat[:, :, 0] + 1.0e-12))

    def test_stationary_and_changes(self):
        t, _ = sample()
        rest = Trial.measured(np.repeat(t.start[1:], 7, axis=0))
        x = solve(rest, lead.BASE)[0]
        self.assertLess(np.max(np.abs(x - x[1])), 1.0e-12)
        original = solve(t, lead.BASE)[0]
        for config in [
            replace(lead.BASE, drag=0.202),
            replace(lead.BASE, memory=0.7),
            replace(lead.BASE, law="slider"),
            replace(lead.BASE, hub=0.0, plug=0.0),
        ]:
            self.assertGreater(np.max(np.abs(solve(t, config)[0] - original)), 0.0002)
        changed = t.start.copy()
        changed[1, 1, 6, 0] += 0.012
        m = solve(replace(t, start=changed), lead.BASE)[0]
        self.assertGreater(np.max(np.abs(m[2:, 1] - original[2:, 1])), 0.0002)
        np.testing.assert_array_equal(m[:, 0], original[:, 0])

    def test_material_contact_has_memory(self):
        t, _ = sample()
        stick = Law(law="slider", rounding=1.1, drag=0.15)
        a, d = solve(t, stick)
        b, z = solve(t, replace(stick, law="viscous", drag=stick.drag / stick.rounding))
        np.testing.assert_allclose(a[2], b[2], atol=1.0e-7, rtol=0)
        self.assertGreater(np.max(np.abs(a[4:] - b[4:])), 0.0001)
        self.assertTrue((d[2:, :, 5] > 1.0e-6).any())
        self.assertTrue((d[2:, :, 5] < 1.0e-8).any())
        self.assertGreater(z[2:, :, 5].mean(), 0.001)

    def test_scale_rotation_and_reflection(self):
        t, _ = sample()
        m = Law(law="slider", drag=0.12)
        original = solve(t, m)[0]
        for R in (np.array([[0.8, -0.6], [0.6, 0.8]]), np.diag([1.0, -1.0])):

            def transform(p, mat=R):
                return 1.75 * p @ mat + [0.3, -0.24]

            s = Trial(transform(t.start), transform(t.ends), t.angle * np.linalg.det(R))
            np.testing.assert_allclose(
                solve(s, m)[0], transform(original), atol=2.0e-7, rtol=0.0
            )

    def test_rejection(self):
        t, _ = sample()
        for cfg in (
            Law(memory=-1.0),
            Law(iterations=61),
            Law(law="contact"),
            Law(plug=np.nan),
        ):
            with self.assertRaises(ValueError):
                solve(t, cfg)
        seed = t.start.copy()
        seed[1, :, 2] = seed[1, :, 1]
        with self.assertRaises(ValueError):
            solve(replace(t, start=seed))
        with self.assertRaises(ValueError):
            replace(t, angle=t.angle + 1.0)

    def test_spring_prefix(self):
        t, _ = sample()
        p = np.tile(spring.grid()[5], (4, 1))
        x = spring.native(t, p)
        self.assertTrue(np.isfinite(x).all())
        short = Trial(t.start, t.ends[:8], t.angle[:8])
        np.testing.assert_array_equal(x[:8], spring.native(short, p))
        np.testing.assert_allclose(x[:, :, [0, -1]], t.ends, rtol=0.0, atol=1.0e-12)

    def test_intersections_and_segment_distance(self):
        a = np.array([[[0.0, 0.0], [1.0, 0.0]]])
        for line, d in [
            ([[0.5, -1.0], [0.5, 0.01]], 0.0),
            ([[0.3, 0.0], [0.5, 0.0]], 0.0),
            ([[0.6, 0.3], [0.7, 1.0]], 0.3),
            ([[1.3, 0.4], [1.4, 0.5]], 0.5),
            ([[0.4, 0.1], [0.4, 0.1]], 0.1),
        ]:
            self.assertAlmostEqual(float(metrics.approach(a, np.array([line]))[0]), d)
        _, x = sample()
        x[2:6, 1] = x[2:6, 0, ::-1]
        x[7, 3, 4] = x[7, 3, 5]
        np.testing.assert_allclose(
            metrics.proximity(x), metrics.reference(x), atol=1.0e-8, rtol=0.0
        )
        self.assertTrue((metrics.proximity(x)[:4, 0] == 0).all())

    def test_failure_score_and_objectives(self):
        _, x = sample()
        y = x.copy()
        y[7:, 1, 8, 1] += 0.025
        known = metrics.before(x)
        r = metrics.evaluate(y, x, known)
        self.assertAlmostEqual(r["miss"], 10 / (15 * 4))
        self.assertAlmostEqual(r["mm"], 25 * 10 / (15 * 56))
        self.assertAlmostEqual(r["delta_mm"], 25 * 4 / (11 * 56))
        self.assertAlmostEqual(r["edge_mm"], 2 * 25 * 10 / (15 * 60))
        y[4, 2, 6, 0] = np.nan
        r = metrics.evaluate(y, x, known)
        self.assertEqual(r["failed"], 1)
        self.assertEqual(r["mm"], 1000.0)
        self.assertEqual(r["fp"] + r["fn"], 6 * 15)
