"""Cases with exactly known explanations and attainable errors."""

import itertools
import unittest

import numpy as np

from experiments.expansion import method as m
from experiments.expansion import score
from scripts import check_expansion as audit
from scripts.check_board import match


class ExpansionTest(unittest.TestCase):
    def test_projection(self):
        # The coordinate box contains zero but the line segment does not.
        x = np.zeros((1, 3))
        options = np.array([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]])
        box, low, high = score.distances(x, options)
        self.assertEqual(box, 0.0)
        self.assertAlmostEqual(low, 2**-0.5)
        self.assertAlmostEqual(low, high)
        np.testing.assert_allclose(
            score.distances(x, np.concatenate((options, -options))), 0.0
        )
        rng = np.random.default_rng(41)
        for _ in range(10):
            points = rng.normal(size=(6, 20, 3))
            truth = rng.normal(size=(20, 3))
            _, lb, ub = score.distances(truth, points)
            w = rng.dirichlet(np.ones(6), 20)
            self.assertLessEqual(lb, ub + 1e-9)
            self.assertLessEqual(
                lb,
                np.linalg.norm(
                    np.einsum("ij,jik->ik", w, points) - truth, axis=1
                ).mean()
                + 1e-9,
            )

    def test_changes_only(self):
        rng = np.random.default_rng(51)
        x = rng.normal(size=(9, 161, 13, 3))
        s = m.sense(x)
        x[3:] += 12
        x[:3, 146:] += 32
        x[:3] += np.array([5.0, 6.0, -8.0])
        np.testing.assert_allclose(m.sense(x), s, atol=1e-10)
        self.assertEqual(s.shape, (9, 2))

    def test_boundary_and_forced(self):
        g = np.full((15, 2), 21.0)
        g[:2] = 10.0
        g[5] = 1.0
        g[8] = 0.0

        def first(rule):
            return int(m.choose(g, rule)[0])

        for rule, expected in (
            ("revised", 3),
            ("fallback", 3),
            ("unconditional", 128),
            ("sphere_mean", 448),
            ("sphere_fit", 256),
            ("pooled", 256),
            ("pooled_set", 259),
        ):
            self.assertEqual(first(rule), expected)
        g[:2] = 15.0
        self.assertEqual(first("revised"), 256)
        self.assertEqual(first("fallback"), 32)
        g[8] = 20.0
        self.assertEqual(first("revised"), 256)
        self.assertEqual(first("cautious"), 7)
        with self.assertRaises(ValueError):
            m.choose(g, "other")

    def test_segment(self):
        g = np.ones((15, 2)) * 30.0
        g[0] = [-8.0, -4.0]
        g[3] = [12.0, 6.0]
        self.assertAlmostEqual(score.segment_gap(g), 0.0)
        idx, w = m.interpolate(g)
        self.assertEqual(idx[0], 0)
        self.assertAlmostEqual(w[0], 0.4)
        rng = np.random.default_rng(66)
        for _ in range(35):
            g = rng.integers(-14, 15, (15, 2)).astype(float)
            self.assertAlmostEqual(score.segment_gap(g), audit.segment(g))
            idx, w = m.interpolate(g)
            for i, t, d in zip(idx, w, m.DELTA, strict=True):
                j, v = audit.fits(g + d)
                self.assertEqual(i, j)
                self.assertAlmostEqual(t, v)
            for name in m.NAMES:
                result = m.choose(g, name)
                residual = abs(g + m.DELTA[:, None])
                dev = (
                    residual[:, :, int(name == "vertical")]
                    if name in ("lateral", "vertical")
                    else residual.max(2)
                )
                expected = [audit.eligible(e, name) for e in dev]
                np.testing.assert_array_equal(result, expected)

    def test_motion(self):
        p = np.ones((6, 159))
        x = np.zeros((6, 159, 10, 3))
        y = x.copy()
        y[:, :, :, 2] = 9.0
        s = score.loss(y, p, x, p.astype(bool))
        np.testing.assert_allclose(s, [9, 0, 0, 9, 9, 0, 1, 159, 0, 0])

    def test_independent_statistics(self):
        rng = np.random.default_rng(133)
        keys = list(range(24))
        checks = [
            {
                "case": k,
                "side": h,
                "challenge": 33,
                "unsupported": 14,
                "sure_reject": int(h == "ball"),
                "sure_accept": int(h != "ball"),
                "material_lower": float(rng.uniform(3, 5)),
                "all_lower": float(rng.uniform(2, 3)),
            }
            for k, h in itertools.product(keys, audit.FIXTURES)
        ]
        data = [
            {
                "case": k,
                "side": h,
                "rule": name,
                **{c: float(rng.uniform()) for c in audit.SCORE},
            }
            for k, h, name in itertools.product(
                keys, audit.FIXTURES, sorted(audit.METHODS)
            )
        ]
        inputs = {
            "checks": checks,
            "motion": data,
            "quality": [
                {
                    "clearance_mm": 3.0,
                    "peak_N": 0.5,
                    "accel_m_s2": 0.0,
                    "tracking_mm": 0.0,
                    "depth_mm": 0.0,
                }
            ],
        }
        ours = score.conclusions(keys, inputs, False)
        theirs = audit.results(
            keys,
            {(r["case"], r["side"], r["rule"]): r for r in data},
            {(r["case"], r["side"]): r for r in checks},
            True,
            False,
        )
        match(ours, theirs)
        self.assertTrue(ours["detection"])
        inputs["quality"][0]["depth_mm"] = 1.01
        self.assertFalse(score.conclusions(keys, inputs, False)["detection"])
