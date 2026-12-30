"""Exposure control, coordinate ambiguity and moving-ray falsification tests."""

import subprocess
import unittest

import numpy as np

from experiments.board import ray_audit
from experiments.field import score
from forge import contrast, field, optical, recenter, strip
from forge.sources import ROOT


def fixture():
    u = np.linspace(0, 1, 16)
    return np.stack(
        [
            np.stack(
                (0.16 + 0.68 * u, 0.24 + 0.27 * i + 0.077 * np.sin(u * np.pi)), axis=-1
            )
            for i in range(4)
        ]
    )


def motion(n):
    x = np.broadcast_to(fixture(), (n, 4, 16, 2)).copy()
    x[..., 1] += np.arange(n)[:, None, None] * 0.0004
    return x


class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/contrast.mk", "contrast"],
            check=True,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
        )

    def test_two_sided(self):
        rng = np.random.default_rng(13)
        a = rng.integers(35, 142, size=(74, 125), dtype=np.uint8)
        b = a.copy().astype(int)
        g = 6
        middle = np.s_[g:-g, g:-g]
        planes = [
            np.minimum(np.roll(b, (y, x), (0, 1)), np.roll(b, (-y, -x), (0, 1))) - b
            for x, y in [(g, 0), (0, g), (g, g), (g, -g)]
        ]
        target = np.full_like(a, 230)
        target[middle] = (230 - 3 * np.maximum.reduce(planes)).clip(20, 230)[middle]
        np.testing.assert_array_equal(contrast.ridges(a), target)
        np.testing.assert_array_equal(contrast.ridges(a + 40), target)
        np.testing.assert_array_equal(contrast.ridges(255 - a, light=True), target)
        step = np.zeros_like(a)
        step[30:] = 190
        self.assertTrue((contrast.ridges(step) == 230).all())
        for invalid in [a[:10], a[:, :20], a.astype(float), np.stack([a, a])]:
            with self.assertRaises(ValueError):
                contrast.ridges(invalid)

    def test_realized_points_and_crossing(self):
        p = fixture()
        b = recenter.construct(p)
        M = np.array([[15.0, -7.0, 3.0]] * 4)
        q = p.copy()
        q[:, 1:-1] += 0.001 * (b.lift @ M[:, :, None]).reshape(4, 14, 2)
        n = b.normal
        positions = q[:, strip.SITES]
        corrected = 1000 * (positions - p[:, strip.SITES])
        np.testing.assert_allclose((corrected * n).sum(-1), M, rtol=0, atol=1e-10)

        # A shifted point has tangential motion. Correcting only its normal
        # component does not in general put the scan through the center.
        def modes(loc):
            x = ray_audit.intersections(
                loc.reshape(1, 12, 2), n.reshape(1, 12, 2), q[None]
            )[0]
            return np.nanmin(abs(x[np.arange(12), np.arange(12) // 3]), -1)

        np.testing.assert_allclose(modes(positions), 0.0, atol=1e-8)
        normal_only = p[:, strip.SITES] + M[:, :, None] * n * 0.001
        self.assertGreater(modes(normal_only).max(), 0.01)
        self.assertTrue(np.all(np.linalg.eigvalsh(b.scatter) > 0))

    def test_rotating_basis_and_missing_reading(self):
        a = fixture()
        x = np.stack([a, a, a, a, -a, -a])

        def detect(t, p, n):
            return np.array([10.0 if t == 2 else np.nan])

        y, tapes = recenter.follow(x, detect, ("cycle",))
        d = y["cycle"] - x
        np.testing.assert_array_equal(y["cycle"][:3], x[:3])
        self.assertGreater(abs(d[3]).max(), 0.001)
        np.testing.assert_allclose(d[4], -d[3] * recenter.PERSISTENCE, atol=1e-12)
        np.testing.assert_allclose(d[5], d[4] * recenter.PERSISTENCE, atol=1e-12)
        for j in (3, 4):
            used = np.flatnonzero(tapes["cycle"][j, :, 0])[0]
            c, k = strip.ADDRESSES[used]
            np.testing.assert_array_equal(
                tapes["cycle"][j, used, 1:3], y["cycle"][j, c, k]
            )

    def test_order_and_exact_budget(self):
        a = fixture()
        b = recenter.construct(a)

        def batch(reverse):
            f = recenter.Filter("batch")
            f.predict(a, b)
            f.mean[:] = 60
            order = np.arange(12)[::reverse]
            f.update(order, np.full(12, 60.0), np.tile([47.0, -47.0, 15.0], 4)[order])
            return f

        x = batch(1)
        y = batch(-1)
        np.testing.assert_allclose(x.mean, y.mean, atol=1e-10)
        np.testing.assert_allclose(x.cov, y.cov, atol=1e-10)
        prior = motion(29)
        result, tapes = recenter.follow(prior, lambda t, x, n: np.sin(x[:, 1]) * 3)
        field.check_tapes(prior, result, tapes)
        self.assertEqual(tapes["batch"][..., 0].sum(), 24)
        self.assertEqual(tapes["cycle"][..., 0].sum(), 26)
        q = tapes["cycle"].copy()
        q[3, 5, 1] += 0.1
        with self.assertRaises(AssertionError):
            recenter.replay(prior, "cycle", q)
        with self.assertRaises(ValueError):
            recenter.follow(prior, lambda t, x, n: np.full(len(x), np.inf))
        recenter.conditional(prior, strip.isotropic(), tapes["open"])
        with self.assertRaises(AssertionError):
            recenter.conditional(prior, strip.isotropic(), tapes["cycle"])

    def test_other_grips_falsify_a_bad_anchor(self):
        prior = motion(30)
        x = prior[:, :, [0, 15]]
        target = prior + np.array([0.012, -0.046])
        moved, d = field.translated({"joint": prior}, target[0, 0, 0])
        np.testing.assert_allclose(moved["joint"], target)
        H = np.random.default_rng(14).normal(size=(6, 2))
        np.testing.assert_allclose(
            optical.design(moved["joint"]) @ field.shift_map(H, d),
            optical.design(prior) @ H,
            atol=1e-13,
        )
        info = score.align(x, target, d)
        self.assertAlmostEqual(info["unused0_mm"], 0.0)
        self.assertAlmostEqual(info["pair_mm"], 0.0)
        wrong = prior.copy()
        wrong[0, 0, 0] += d
        check = score.align(x, wrong, d)
        self.assertAlmostEqual(check["unused_before_mm"], 0.0)
        self.assertGreater(check["unused0_mm"], 45.0)
        self.assertGreater(check["pair_mm"], 0.0)
