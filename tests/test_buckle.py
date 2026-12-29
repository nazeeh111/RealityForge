"""Falsify a local stability claim using independent finite differences."""

import json
import subprocess
import unittest
from dataclasses import replace

import numpy as np

from forge import buckle, lead, table
from forge.planar import Trial, solve
from forge.sources import ROOT


def independent(q, start, previous, anchor, drive, law):
    """Direct sum in scaled Cartesian coordinates. No analytic derivatives."""
    edges = np.diff(start, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    unit = lengths.mean()
    rest = np.arctan2(edges[:, 1], edges[:, 0])
    v = np.stack([np.cos(q), np.sin(q)], axis=1) * lengths[:, None] / unit
    ends = drive[:4].reshape(2, 2) / unit
    gap = v.sum(0) - (ends[1] - ends[0])
    path = ends[0] + v.cumsum(0) - np.arange(1, len(q) + 1)[:, None] / len(q) * gap
    rel = (anchor if law.law == "slider" else previous) / unit
    r = np.linalg.norm(path[:-1] - rel[1:-1], axis=1)
    if law.law == "viscous":
        cost = 0.5 * r * r
    elif law.law == "slider":
        cost = np.where(
            r > law.rounding, r - law.rounding / 2, r**2 / (2 * law.rounding)
        )
    else:
        cost = np.hypot(r, law.rounding) - law.rounding

    def wrap(values):
        return (values + np.pi) % (2 * np.pi) - np.pi

    curve = wrap(np.diff(q) - law.memory * wrap(np.diff(rest)))
    sockets = wrap((q - rest)[[0, -1]] - drive[4:])
    return (
        np.sum(curve**2) / 2
        + law.stretch * np.sum(gap**2) / (2 * len(q))
        + np.dot(sockets**2, [law.hub, law.plug]) / 2
        + law.drag * cost.sum()
    )


class Buckling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("planar", "buckle"):
            subprocess.run(
                ["make", "-f", f"native/{name}.mk", name],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )

    def test_pinned_critical_load(self):
        for n in (7, 15, 31, 39):
            p = np.column_stack([np.linspace(0.0, 0.55, n + 1), np.zeros(n + 1)])
            critical = 4 * np.sin(np.pi / (2 * n)) ** 2 / 500.0
            law = replace(lead.BASE, stretch=500.0, hub=0.0, plug=0.0, drag=0.0)
            for relative in (0.8, 1.0, 1.2):
                change = critical * relative
                drive = np.array([0.0, 0.0, 0.55 * (1.0 - change), 0.0, 0.0, 0.0])
                _, g, H, d = buckle.variation(p, p, p, drive, law, np.zeros(n))
                v = np.diff(np.eye(n), axis=0)
                exact = (
                    v.T @ v + (500.0 / n) * np.ones((n, n)) - 500.0 * change * np.eye(n)
                )
                np.testing.assert_allclose(H, exact, rtol=0, atol=2.0e-11)
                np.testing.assert_array_equal(g, np.zeros(n))
                self.assertAlmostEqual(d, 500.0 * (critical - change), places=10)

    def test_second_variation(self):
        rng = np.random.default_rng(174)
        for family in buckle.DRAG:
            for n in (5, 15, 40):
                u = 0.2 * rng.normal(size=n)
                lengths = rng.uniform(0.025, 0.05, n)
                start = np.vstack(
                    (
                        [0.25, 0.16],
                        lengths[:, None] * np.stack([np.cos(u), np.sin(u)], axis=-1),
                    )
                ).cumsum(0)
                theta = u + rng.normal(size=n) * 0.14
                prev = start + 0.006 * rng.normal(size=start.shape)
                anc = start + 0.012 * rng.normal(size=start.shape)
                d = np.r_[start[0] + 0.002, start[-1] - 0.024, 0.23, -0.14]
                law = replace(
                    lead.BASE, law=family, drag=0.15, memory=0.28, rounding=0.21
                )
                data = (start, prev, anc, d, law)
                e, g, H, direction = buckle.variation(*data, theta)
                self.assertAlmostEqual(e, independent(theta, *data), places=10)
                self.assertAlmostEqual(direction, np.linalg.eigvalsh(H)[0], places=9)
                for _ in range(5):
                    h = 2.0e-4
                    v = rng.normal(size=n)
                    v /= np.linalg.norm(v)
                    left, right = [
                        independent(theta + s * h * v, *data) for s in (-1, 1)
                    ]
                    self.assertAlmostEqual(
                        (right - left) / (2 * h), v @ g, delta=2.0e-6
                    )
                    self.assertAlmostEqual(
                        (right + left - 2 * e) / h**2, v @ H @ v, delta=3.0e-5
                    )

    def test_unstable_stationary_point(self):
        t = buckle.compression()
        d = np.r_[t.ends[28, 0].ravel(), 0.0, 0.0]
        p = t.start[1, 0]
        energy, g, H, q = buckle.variation(p, p, p, d, lead.BASE, np.zeros(15))
        self.assertAlmostEqual(energy, 7.906, places=10)
        self.assertLess(np.max(abs(g)), 1.0e-12)
        self.assertLess(q, -1.0)
        self.assertLess(np.linalg.eigvalsh(H)[0], -1.0)
        u = np.repeat(t.ends[28:29], 4, axis=0)
        u[:2] = t.ends[:2]
        b = Trial(t.start, u, np.zeros((4, 1, 2)))
        x, _, check = buckle.rollout(b)
        self.assertEqual(check["status"][2, 0], 3)
        self.assertLess(check["positive"][2, 0], energy / 2)
        self.assertLess(check["negative"][2, 0], energy / 2)
        self.assertGreater(check["separation_mm"][2, 0], 150.0)
        self.assertLess(abs(check["positive"][2, 0] - check["negative"][2, 0]), 1e-9)
        np.testing.assert_array_equal(x, solve(b, lead.BASE)[0])

    def test_mirror_intervention_preserves_command_and_history(self):
        t = buckle.compression()
        neutral, z, base = buckle.rollout(t)
        x, stats = solve(t, lead.BASE)
        np.testing.assert_array_equal(neutral, x)
        np.testing.assert_array_equal(z, stats)
        for law in (
            lead.BASE,
            replace(lead.BASE, law="slider", drag=0.005, rounding=0.14),
        ):
            a, s, q = buckle.rollout(t, law, [1])
            b, _, _ = buckle.rollout(t, law, [-1])
            self.assertLess(np.max(np.abs(a[:, :, [0, 15]] - t.ends)), 1.0e-12)
            np.testing.assert_allclose(a, b * [1.0, -1.0], atol=1.0e-10, rtol=0)
            self.assertGreater(np.max(a[:, :, 7, 1]), 0.06)
            self.assertLess(s[27, 0, 4], z[27, 0, 4] * 0.5)
            j = np.flatnonzero(q["side"][:, 0])[0]
            np.testing.assert_array_equal(a[:j], b[:j])
            self.assertEqual(q["status"][j, 0], 3)
            self.assertTrue(np.all(s[:, :, 0] + 1.0e-10 >= s[:, :, 1]))
            # Opposite branches stay opposite under a change of units and axes.
            R = np.array([[0.0, 1.0], [-1.0, 0.0]])

            def transform(v, rotation=R):
                return 1.37 * (v @ rotation) + [0.63, -0.18]

            moved = Trial(transform(t.start), transform(t.ends), t.angle)
            rotated, _, _ = buckle.rollout(moved, law, [1])
            np.testing.assert_allclose(transform(a), rotated, rtol=0, atol=1.0e-6)
            early = Trial(t.start, t.ends[:32], t.angle[:32])
            np.testing.assert_array_equal(buckle.rollout(early, law, [1])[0], a[:32])
        self.assertTrue(np.any(base["status"] == 3))

    def test_no_false_branch_in_extension_or_no_load(self):
        t = buckle.compression()
        t.ends[2:, 0, 1, 0] = 0.61
        x, _, q = buckle.rollout(t, sides=[-1])
        self.assertFalse((q["status"] > 0).any())
        self.assertEqual(np.max(np.abs(x[..., 1])), 0.0)
        np.testing.assert_array_equal(x, solve(t, lead.BASE)[0])

    def test_portable_choices_and_nonsmooth_yield(self):
        t = buckle.compression()
        program = buckle.document(t, lead.BASE, [1])
        m, law, v = buckle.parse(json.loads(json.dumps(program)))
        self.assertEqual(v, [1])
        np.testing.assert_array_equal(t.start, m.start)
        self.assertEqual(law, lead.BASE)
        with self.assertRaises(ValueError):
            table.parse(program)
        for sides in ([True], [2], [1, 1], None):
            with self.assertRaises(ValueError):
                buckle.parse(dict(program, branch=sides))
        point = t.start[0, 0]
        with self.assertRaises(ValueError):
            buckle.variation(
                point,
                point,
                point + [0.0, 0.008],
                np.r_[point[0], point[-1], 0.0, 0.0],
                replace(lead.BASE, law="slider", rounding=0.2),
                np.zeros(15),
            )
