"""Independent scalar checks for the minimax decision kernel."""

import itertools
import subprocess
import unittest

import numpy as np

from forge.banks import branch_risks, decide
from forge.sources import ROOT


def exhaustive(w, c, z, width, bias):
    # Compute the common offset worst case by direct substitution at the
    # two window ends and every clipped interior knot. Keep all affine
    # candidates separately and intersect them even when dominated.
    w = w / w.sum(1, keepdims=True)
    cost = c - c.min(0)
    best = (cost @ w.T).max(1).min()
    for row in z:
        shifts = np.r_[row - width, row + width]
        breaks = np.unique(np.r_[shifts - bias, shifts + bias])
        for a, b in itertools.permutations(range(len(c)), 2):

            def lines(th, row=row, shifts=shifts, a=a, b=b):
                e = np.r_[-bias, bias, np.clip(th - shifts, -bias, bias)]
                prob = np.clip(0.5 + (row + e[:, None] - th) / (2 * width), 0, 1)
                return (((1 - prob) * cost[a] + prob * cost[b]) @ w.T).ravel()

            y = [lines(x) for x in breaks]
            for x0, x1, v0, v1 in zip(breaks, breaks[1:], y, y[1:]):
                d = v1 - v0
                r, s = np.tril_indices(len(d), -1)
                gap = d[r] - d[s]
                nz = gap != 0
                t = (v0[s[nz]] - v0[r[nz]]) / gap[nz]
                f = np.r_[0.0, 1.0, t[(t > 0) & (t < 1)]]
                best = min(best, (v0 + f[:, None] * d).max(1).min())
    return best


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-f", "native/banks.mk", "banks"], cwd=ROOT, check=True)

    def test_two_banks_need_an_interior_crossing(self):
        w = np.eye(2)
        c = np.array([[0, 10], [10, 0]])
        z = np.array([[-3.0, 3.0]])
        p = decide(w, c, z, width=6, bias=1)
        self.assertAlmostEqual(p["cut"], 0.0)
        self.assertAlmostEqual(p["fixed"], 10.0)
        self.assertAlmostEqual(p["best"], 10.0 / 3)
        self.assertEqual((p["site"], p["no"], p["yes"]), (0, 0, 1))
        self.assertTrue(p["measure"])
        self.assertEqual(p["offset"], [1.0, -1.0])
        for price in [7.0, 10.0 - 10.0 / 3]:
            paid = decide(w, c, z, width=6, bias=1, price=price)
            self.assertFalse(paid["measure"])
            self.assertEqual(paid["risk"], 10.0)

    def test_shared_offset_can_have_an_interior_worst_case(self):
        c = np.array([[10.0, 0], [0.0, 10.0]])
        p = {"site": 0, "no": 0, "yes": 1, "cut": 0.0}
        risk, delta = branch_risks(
            np.ones((1, 2)), c, np.array([[-3.0, 3.0]]), 1.0, 6.0, p
        )
        self.assertEqual(float(risk[0]), 10.0)
        self.assertLess(abs(float(delta[0])), 6.0)

    def test_joint_search(self):
        for seed in range(16):
            rng = np.random.default_rng(seed)
            n = 2 + seed % 4
            w = rng.random((1 + seed % 3, n))
            c = rng.integers(0, 26, (2 + seed % 2, n)).astype(float)
            z = rng.integers(-8, 9, (2, n)).astype(float)
            width = 0.5 + seed % 5
            bias = (0.0, 0.5, 2.0, 8.0)[seed % 4]
            d = decide(w, c, z, width=width, bias=bias)
            self.assertAlmostEqual(
                d["best"], exhaustive(w, c, z, width, bias), places=7
            )
            scaled = decide(
                w[::-1, ::-1] * 3,
                c[:, ::-1] + 4,
                z[:, ::-1] - 7,
                width=width,
                bias=bias,
            )
            self.assertAlmostEqual(d["best"], scaled["best"], places=7)
            precise = decide(w, c, z, width=width, bias=0)
            self.assertLessEqual(precise["best"], d["best"] + 1.0e-8)

    def test_contradictory_experiments_and_degenerate_answers(self):
        w = [[1, 1, 0, 0], [0, 0, 1, 1]]
        c = [[1, 0, 0, 1], [0, 1, 1, 0]]
        z = [[-5.0, 5.0, -5.0, 5.0]]
        self.assertTrue(decide(w[:1], c, z, width=1.0)["measure"])
        plan = decide(w, c, z, width=1.0)
        self.assertEqual(plan["site"], -1)
        self.assertFalse(plan["measure"])
        self.assertEqual(plan["best"], 0.5)
        self.assertFalse(decide([[1]], [[2.0]], [[2.0]])["measure"])

    def test_noise_is_not_information(self):
        for bias in (0.0, 1.0):
            for price in (0.0, 4.0):
                d = decide(
                    np.eye(2), [[0, 10], [10, 0]], [[0, 0]], bias=bias, price=price
                )
                self.assertFalse(d["measure"])
                self.assertAlmostEqual(d["lower"], 5.0)
                self.assertAlmostEqual(d["upper"], 5.0)
                np.testing.assert_allclose(d["mix"], [0.5, 0.5])
                self.assertLess(d["best"], d["fixed"])

    def test_more_than_two_moves_needed(self):
        for n in (3, 6, 12):
            d = decide(np.eye(n), 1 - np.eye(n), np.zeros((1, n)))
            self.assertFalse(d["measure"])
            self.assertAlmostEqual(d["lower"], 1 - 1 / n)
            np.testing.assert_allclose(d["mix"], np.full(n, 1 / n))
            np.testing.assert_allclose(d["dual"], np.full(n, 1 / n))

    def test_both_sides_certify_the_optimum(self):
        rng = np.random.default_rng(9237)
        for j in range(120):
            a = 1 + j % 12
            g = 1 + (j // 9) % 12
            w = rng.integers(1, 30, (g, 16))
            c = rng.integers(0, 18, (a, 16))
            if j % 2 == 0:
                w[-1] = w[0]
                c[-1] = c[0]
            d = decide(w, c, rng.normal(size=(1, 16)))
            regret = (w / w.sum(1, keepdims=True)) @ (c - c.min(0)).T
            np.testing.assert_array_less(regret @ d["mix"], d["upper"] + 1e-7)
            np.testing.assert_array_less(d["lower"] - 1e-7, d["dual"] @ regret)
            self.assertLessEqual(d["upper"], d["fixed"] + 1e-7)

    def test_invalid_inputs(self):
        for field, value in [
            ("weights", [[1, -1]]),
            ("weights", [[0, 0]]),
            ("weights", [[0, 1], [0, 0]]),
            ("weights", [[1, 1]] * 13),
            ("weights", [[0] * 129]),
            ("costs", [[np.nan, 0]]),
            ("costs", [[1, -2]]),
            ("costs", [[1, 2]] * 13),
            ("readings", [[1, np.inf]]),
            ("readings", [[1, 2, 3]]),
            ("readings", [[0, 0]] * 257),
            ("width", 0),
            ("price", -5),
            ("bias", -1),
            ("bias", float("nan")),
        ]:
            inputs = {
                "weights": [[1, 1]],
                "costs": [[1, 0], [0, 1]],
                "readings": [[-1, 2]],
            }
            inputs[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                decide(**inputs)


if __name__ == "__main__":
    unittest.main()
