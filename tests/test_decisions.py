"""Independent checks for the finite ambiguity calculation and contact modes."""

import itertools
import math
import unittest
from pathlib import Path

import numpy as np

from experiments.fixture_data import PROGRAMS, action, specimens
from experiments.fixture_run import DEV, SCENE
from forge.certify import compare
from forge.planning import robust_probe
from forge.support import candidates, retain, trajectories


def brute(w, c, x, s, b, e, r, crossings=True):
    # Enumerate both extreme biases and all contaminated priors separately,
    # including every pair of affine lines in every interval. Tiny cases only.
    base = np.argmin(c @ w)
    v = np.eye(len(w)) * r + (1 - r) * w
    d = c + e - np.maximum(c[base] - e, 0.0)
    d[base] = 0.0
    answer = 0.0
    for u in x:
        knots = np.unique(
            (u[:, None] + np.array([-s - b, s - b, -s + b, s + b])).ravel()
        )
        for lo, hi in itertools.pairwise(knots):
            p = np.clip(
                0.5
                + (
                    u[None, :, None]
                    + np.array([-b, b])[None, None, :]
                    - np.array([lo, hi])[:, None, None]
                )
                / (2 * s),
                0.0,
                1.0,
            )
            for j, k in itertools.permutations(range(len(c)), 2):
                h = np.max(
                    (1 - p) * d[j][None, :, None] + p * d[k][None, :, None], axis=2
                )
                lines = h @ v.T
                points = [0.0, 1.0]
                if crossings:
                    for a, i in itertools.combinations(range(len(w)), 2):
                        d0, d1 = lines[:, a] - lines[:, i]
                        if d0 * d1 < 0:
                            points.append(d0 / (d0 - d1))
                value = min(np.max((1 - t) * lines[0] + t * lines[1]) for t in points)
                answer = max(answer, -value)
    return answer


@unittest.skipUnless(
    Path("build/probe.so").is_file(),
    "make -f native/experimental.mk for minimax extension",
)
class TestAmbiguity(unittest.TestCase):
    def test_same_comparator_after_roundoff_tie(self):
        from experiments.fixture_decision import guarded_policy

        w = np.ones(18) / 18
        cost = np.array([[5.0] * 6 + [23.0] * 12, [17.0] * 18])
        obs = np.array([[0.0] * 6 + [60.0] * 12])
        z = guarded_policy(w, cost, obs)
        self.assertEqual(z["none"], compare(w, cost, obs)["base"])
        if z["none"] == 1:
            self.assertEqual(z["guarded"][2:], [0, 1])
            self.assertAlmostEqual(z["lower_bound_mm"], 1.2)
        else:
            self.assertEqual(z["abstain"], 1)
        omit = guarded_policy(w, cost, np.zeros_like(obs))
        self.assertEqual(omit["guarded"][2:], [omit["none"]] * 2)

    def test_crossing(self):
        w = np.array(
            [
                0.1633265778240902,
                0.48564907696225734,
                0.17862730261595675,
                0.1723970425976957,
            ]
        )
        c = np.array(
            [[86.0, 46, 85, 7], [51, 64, 33, 41], [37, 44, 38, 91], [7, 73, 63, 37]]
        )
        x = np.array([[55.0, 88, 50, 44]])
        args = (w, c, x, 10.0, 3.0, 3.0, 0.35)
        z = compare(*args)
        self.assertAlmostEqual(z["threshold"], 42.26315789473684)
        self.assertAlmostEqual(z["gain"], brute(*args), places=10)
        self.assertLess(brute(*args, crossings=False), z["gain"] - 1.0e-3)

    def test_finite_design(self):
        g = np.random.default_rng(7241)
        for _ in range(14):
            w = g.dirichlet(np.ones(3))
            x = g.uniform(-16.0, 35.0, (3, 3))
            c = g.uniform(0.0, 125.0, (3, 3))
            with self.subTest(w=w):
                s, b, e, r = (
                    g.uniform(0.5, 8.0),
                    g.uniform(0.0, 3.0),
                    g.uniform(0.0, 4.0),
                    g.uniform(0.0, 0.25),
                )
                z = compare(w, c, x, s, b, e, r)
                self.assertAlmostEqual(z["gain"], brute(w, c, x, s, b, e, r), places=9)
                no_loss = compare(w, c, x, s, b, 0.0, 0.0)
                self.assertAlmostEqual(
                    no_loss["gain"], robust_probe(w, c, x, s, b)[2], places=9
                )
                self.assertLessEqual(z["gain"], no_loss["gain"] + 1.0e-8)
                self.assertLessEqual(
                    compare(w, c, x, s, b, e * 2, r)["gain"], z["gain"] + 1.0e-8
                )
                self.assertLessEqual(
                    compare(w, c, x, s, b, e, r + 0.17)["gain"], z["gain"] + 1.0e-8
                )

    def test_exact_reading_and_skip(self):
        z = compare([0.5, 0.5], [[0, 100], [100, 0]], [[20, 80]])
        self.assertAlmostEqual(z["gain"], 41.4)
        self.assertEqual(z["no"], 0)
        self.assertEqual(z["yes"], 1)
        z = compare([0.5, 0.5], [[0, 5], [5, 0]], [[0, 1]])
        self.assertEqual(z["index"], -1)
        self.assertEqual(z["no"], z["yes"])
        with self.assertRaises(ValueError):
            compare([1.0], [[0]], [[math.inf]])


class TestSupport(unittest.TestCase):
    def test_equivalent_embedding(self):
        t = action(next(specimens(*DEV)), PROGRAMS[1])
        from dataclasses import replace

        t = replace(t, driver=t.driver[:22])
        a, h = trajectories(t, SCENE, candidates("switch"), True)
        b, g = trajectories(t, SCENE, candidates("parked"), True)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(h, g)

    def test_contact_truth_required(self):
        from experiments.fixture_score import confusion

        hit = np.array([False, False, True, True])
        with self.assertRaisesRegex(ValueError, "contact"):
            confusion(hit, np.array([0.0, 0.0, np.nan, 0.01]))
        self.assertEqual(
            confusion(hit, np.array([0.0, 0.0, 0.005, 0.00501])),
            {"tp": 1, "fp": 1, "tn": 0, "fn": 0, "onset_ms": 10},
        )

    def test_ambiguity(self):
        bank = candidates("switch")
        values = np.array([0.0, 1.0, 5.0, 7.0, 8.0, 12.0] * 3)
        keep, p = retain(values, bank, count=6, preserve=True)
        self.assertEqual({bank[i].surface for i in keep}, {"plane", "none", "ball"})
        np.testing.assert_allclose(p, 1 / 6.0)
