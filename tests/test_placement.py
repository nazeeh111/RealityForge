"""Compare cached C++ forks with complete histories and audit UI exports."""

import json
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from forge import buckle
from forge import placement as plan
from forge.planar import Law
from forge.sources import ROOT


class Placement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("buckle", "option"):
            subprocess.run(
                ["make", "-f", f"native/{name}.mk", name],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )

    def test_forks(self):
        rod = buckle.compression()
        for name, side, handle in (
            ("viscous", 1, 1),
            ("slider", -1, 0),
            ("slide", 1, 0),
        ):
            with self.subTest(name=name):
                law = Law(law=name, memory=0.65, hold=0.8, rounding=0.12)
                prefix = replace(
                    rod, ends=rod.ends[:33].copy(), angle=rod.angle[:33].copy()
                )
                prefix.ends[2:, 0, 0, 1] = np.sin(np.arange(31) / 8) * 0.021
                prefix.angle[2:, 0, 0] = np.arange(31) * 0.004
                actions = plan.future(prefix, handle, plan.actions(115))
                branches, strain = plan.run(prefix, law, side, actions)
                for a in (0, 4, 16, 19, 24):
                    path, stats, _ = buckle.rollout(
                        plan.action_trial(prefix, actions[a]), law, [side]
                    )
                    np.testing.assert_allclose(
                        branches[a], path[-9:, 0], atol=1e-12, rtol=0
                    )
                    np.testing.assert_allclose(
                        strain[a],
                        [stats[:-8, 0, 4].max(), stats[-8:, 0, 4].max()],
                        atol=1e-12,
                        rtol=0,
                    )

    def test_noise(self):
        loss = np.array([[0.0, 10.0], [10.0, 0.0]])
        for gap, expected in ((8.0, 10.0), (8.000000015, 10.0), (8.000001, 0.0)):
            xy = np.array([[0.0, 0.0], [0.0, gap]])
            self.assertEqual(plan.all_directions([xy], loss, 4.0), expected)
            z = xy[:, 1] - gap / 2
            self.assertEqual(plan.attainable(loss, z, 4.0), expected)
            self.assertEqual(len(plan.compatible(z, 0.0, 4.0)), 2 if expected else 0)
        self.assertEqual(plan.attainable(loss, np.zeros(2), 0.0), 10.0)
        for b in [np.inf, 1.0e4, -1]:
            with self.assertRaises(ValueError):
                plan.actions(b)

    @unittest.skipUnless(
        shutil.which("node"), "Node.js is needed for the browser exports"
    )
    def test_foreign_decisions(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run(
                ["node", "tests/choice.cjs", out],
                check=True,
                cwd=ROOT,
                stdout=subprocess.DEVNULL,
            )

            def load(name):
                return json.loads((Path(out) / (name + ".json")).read_text())

            for name in (
                "early",
                "reach",
                "unmeasured",
                "stuck",
                "boundary",
                "regret",
                "mismatch",
            ):
                with self.subTest(export=name):
                    result = plan.verify(load(name))
                    self.assertEqual(result["compatible"] == 0, name == "mismatch")
                    self.assertLessEqual(result["after_mm"], result["before_mm"])
            for key in plan.OUTCOME:
                mismatch = load("mismatch")
                mismatch[key] = load("reach")[key]
                with self.assertRaises(ValueError):
                    plan.verify(mismatch)
            for keys, value in [
                (("question", "before", "action"), -1),
                (("question", "selected", "witness", "action"), -1),
                (("question", "selected", "witness", "eligible"), []),
                (("question", "selected", "witness", "witness"), 100),
                (("question", "selected", "origin", 0), 1e4),
                (("program", "ends", -1, 0, 1, 0), -0.3),
                (("program", "branch", 0), 0),
                (("compatible", 0), 101),
                (("miss_mm",), 0),
                (("goal", 0), 1e12),
                (("action",), True),
            ]:
                with self.subTest(edit=keys):
                    packet = load("reach")
                    item = packet
                    for key in keys[:-1]:
                        item = item[key]
                    item[keys[-1]] = value
                    with self.assertRaises(ValueError):
                        plan.verify(packet)
