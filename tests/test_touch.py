"""Verify exact one-bit risk and motion forecasts without test responses."""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import fixture_data as simulator
from experiments.touch import method, run, score
from forge import planning
from forge.questions import Choices
from forge.sources import ROOT


class Questions(unittest.TestCase):
    def test_knots_and_blind(self):
        # Exhaust ordered action pairs independently. Also evaluate every
        # midpoint so both sides of every likelihood breakpoint are covered.
        rng = np.random.default_rng(78121)
        for n in (2, 5, 9):
            x = rng.normal(size=(7, n)) * 10
            w = rng.uniform(0.3, 1, n)
            w /= w.sum()
            c = rng.uniform(0, 120, (6, 4, n))
            b = Choices.build(x, 6, w)
            paths = rng.normal(size=(n, 13)) * 24
            j = b.informative(paths)
            decisions = b.policies(c, j, 3)
            all_risks = []
            motion = []
            for row in x:
                knots = np.sort(np.r_[row + 6, row - 6])
                for cut in np.r_[knots, (knots[1:] + knots[:-1]) / 2]:
                    yes = np.clip((row + 6 - cut) / 12, 0.0, 1.0)
                    low = w * (1 - yes)
                    high = w * yes
                    risk = np.array(
                        [
                            c[:, a] @ low + c[:, z] @ high
                            for a, z in itertools.product(range(4), repeat=2)
                        ]
                    ).min(0)
                    all_risks.append(risk)
                    loss = 0.0
                    for weights in (low, high):
                        if weights.sum() > 1e-13:
                            center = np.average(paths, axis=0, weights=weights)
                            loss += weights @ np.square(paths - center).mean(1)
                    motion.append(loss)
            by_task = np.array(all_risks)
            found = [v["task"]["estimated"] for v in decisions]
            np.testing.assert_allclose(found, by_task.min(0), atol=1e-8, rtol=0)
            for g in (0, 3):
                common = [z["blind"] for z in decisions[g : g + 3]]
                self.assertEqual(len({(u["site"], u["cut"]) for u in common}), 1)
                self.assertAlmostEqual(
                    np.mean([p["estimated"] for p in common]),
                    by_task[:, g : g + 3].mean(1).min(),
                    places=8,
                )
            means = b.posterior(j) @ paths
            a = b.high[j]
            actual = (w - a) @ np.square(paths - means[0]).mean(1) + a @ np.square(
                paths - means[1]
            ).mean(1)
            self.assertAlmostEqual(actual, min(motion), places=8)

    @unittest.skipUnless(
        (ROOT / "build/decision.so").is_file(), "Optional native Blood build"
    )
    def test_blood(self):
        rng = np.random.default_rng(412)
        z = rng.normal(size=(81, 36)) * 15
        cost = rng.uniform(0, 130, (18, 6, 36))
        b = Choices.build(z, 6.0)
        rows = b.policies(cost, 0)
        for k, row in enumerate(rows):
            q = row["task"]
            p = np.clip((z[q["site"]] - q["cut"] + 6) / 12, 0.0, 1.0)
            i, risk, _, gain = planning.native(b.weights, cost[k], p)
            self.assertEqual(i, row["none"]["no"])
            self.assertAlmostEqual(q["estimated"], risk - gain, places=8)

    def test_unknown_answer_and_ties(self):
        b = Choices.build([[1.0, 1.0]], 6, [1.0, 3.0])
        np.testing.assert_array_equal(b.posterior(0)[0], b.weights)
        idx = b.informative([[1.0], [2.0]])
        instructions = b.policies([[[4.0, 4.0], [4.0 - 1e-12, 4.0]]], idx)[0]
        self.assertTrue(all(z["no"] == z["yes"] == 0 for z in instructions.values()))
        q = {"site": 0, "cut": 0.111, "yes": 0, "no": 0}
        self.assertEqual(score.value([1.1122], [0.31], q), 1.1122)
        for r in ([[np.nan]], [], [[1.0]]):
            with self.assertRaises(ValueError):
                Choices.build(r, 0.0)
        with self.assertRaises(ValueError):
            Choices.build([[0.0, 1.0]], 1.0, [0.0, 0.0])
        with self.assertRaises(ValueError):
            b.policies(np.zeros((1, 2, 2)), 0, 2)

    def test_no_hidden_drivers(self):
        s = next(simulator.specimens(*run.DEVELOPMENT))
        t = [simulator.action(s, c) for c in run.NEW]
        y = method.linear(t)
        q = np.stack([v.driver for v in t])
        np.testing.assert_array_equal(y[:, :, [0, 1, 12]], q[:, :, [0, 1, 12], 1:])
        self.assertEqual(len(set(run.NEW) & set(simulator.PROGRAMS)), 3)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "input").mkdir()
            x = p / "input" / "dev.npz"
            start = np.stack([v.start for v in t])
            np.savez(x, start=start, driver=q)
            self.assertEqual(len(run.trials(p, "dev")), 9)
            np.savez(x, start=start, driver=q, truth=y)
            with self.assertRaises(ValueError):
                run.trials(p, "dev")
            q[6, 12, 8, 2] = 0.05
            np.savez(x, start=start, driver=q)
            with self.assertRaises(ValueError):
                run.trials(p, "dev")

    def test_contact_accounting(self):
        n = (6, 161, 13, 3)
        truth = np.zeros(n)
        estimate = truth.copy()
        estimate[:, 2:, 2:12, 2] = 0.02
        flag = np.zeros((6, 161), bool)
        flag[1, 5:8] = True
        output = score.motion(estimate, np.full((6, 161), 0.25), truth, flag)
        np.testing.assert_allclose(output["mm"], 20.0)
        np.testing.assert_allclose(output["change_mm"], 0.0)
        self.assertAlmostEqual(output["brier"][1], (0.5625 * 3 + 0.0625 * 156) / 159)
        self.assertEqual(output["miss"][1], 3)
        x = np.zeros((1, 9, 161, 13, 3))
        contacts = np.zeros((1, 9, 161), bool)
        contacts[0, 4, -10:] = True
        c = method.losses(method.Menu(x, contacts))
        np.testing.assert_allclose(c[18:, 1] - c[:18, 1], 15.0)
        self.assertEqual(c.shape, (36, 6, 1))

    def test_bootstrap_reselects(self):
        # Artificial costs only. The best control switches across draws.
        from scripts.check_touch import estimate

        keys = [str(i) for i in range(24)]
        group = ("A", "B", "C")
        rows = []
        quality = {}
        for j, k in enumerate(keys):
            for h in group:
                quality[k, h] = {"max_tip_mm": 0.0, "accel_m_s2": 0.0}
                for name, val in [
                    ("new", 3.0),
                    ("a", 5.0 + 1.5 * (-1) ** j),
                    ("b", 5.1 - 1.5 * (-1) ** j),
                ]:
                    rows.append(
                        {
                            "rule": name,
                            "fee": 30,
                            "case": k,
                            "surface": h,
                            "regret_mm": val,
                        }
                    )
        controls = ("a", "b")
        checked = score.comparison(
            rows, keys, "new", controls, "regret_mm", 30, group, False, (0.0, 0.0)
        )
        matrix = {(r["case"], r["surface"], "30", r["rule"]): r for r in rows}
        expected = estimate(
            matrix, {}, keys, group, "new", controls, 30, quality, False, False
        )
        self.assertTrue(checked["pass"])
        self.assertGreater(checked["selections"]["b"], 0)
        self.assertEqual(checked["selections"], expected["selections"])
        np.testing.assert_allclose(checked["interval"], expected["interval"], atol=1e-9)
        quality[keys[0], "A"]["max_tip_mm"] = 6.0
        failed = estimate(
            matrix, {}, keys, group, "new", controls, 30, quality, False, False
        )
        self.assertFalse(failed["pass"])
