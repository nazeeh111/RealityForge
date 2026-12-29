"""Unseen future, outcome custody, comparison weights and failure handling."""

from __future__ import annotations

import functools
import operator
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.regrasp import data, decision, evaluate, forecast, models
from experiments.regrasp.roster import NAMES, ROSTER
from forge.partial import mask
from forge.world import Trial


def fixture():
    meta = read(ROSTER)["objects"]["BDLO1"]
    points = meta["points"]
    y = np.random.default_rng(5).normal(0.0, 0.01, size=(500, points, 3))
    y[:, :, 0] += np.arange(points) * 0.06
    return Trial.measured(meta["chains"], meta["grips"], y), y, meta


def fake_scores():
    roster = {
        "BDLO1": {"groups": ["a", "a", "a", "b", "c"]},
        "BDLO3": {"groups": ["d", "e"]},
    }
    rows = []
    for o in NAMES:
        for i, g in enumerate(roster[o]["groups"]):
            for k in models.methods():
                val = (
                    (4 if g == "a" else 9) if k == models.PRIMARY else 15 + (k != "tcn")
                )
                rows.append(
                    {
                        "object": o,
                        "group": g,
                        "clip": f"{i:03d}",
                        "method": k,
                        "failure": "",
                        **dict.fromkeys(decision.DISTANCES, float(val)),
                    }
                )
    return roster, rows


class Governance(unittest.TestCase):
    def test_equal_specimens_and_complete_scores(self):
        reg, rows = fake_scores()
        _, results = decision.evaluate(rows, reg)
        d = results["transfer"]
        self.assertEqual(d["best"], "tcn")
        self.assertEqual(d["estimate"], 7.5)
        self.assertEqual(d["leave_one_group_out_mm"]["a"], 6.0)
        self.assertTrue(d["passed"])
        for changed in [
            rows[1:],
            rows + rows[:1],
            [dict(rows[0], down_mm=np.nan), *rows[1:]],
            [dict(rows[0], failure="unstable"), *rows[1:]],
        ]:
            with self.assertRaises(ValueError):
                decision.evaluate(changed, reg)

    def test_safeguards_with_position_gain(self):
        roster, rows = fake_scores()
        for r in rows:
            if r["method"] == models.PRIMARY:
                r["down_response_mm"] = 15.251
            if r["method"] == "rigid" and r["group"] == "e":
                r.update(dict.fromkeys(decision.DISTANCES, decision.PENALTY))
                r["failure"] = "unstable"
        _, out = decision.evaluate(rows, roster)
        d = out["transfer"]
        self.assertFalse(d["passed"])
        self.assertFalse(d["criteria"]["motion"])
        self.assertFalse(d["criteria"]["complete"])

    def test_scored_locations(self):
        t, y, _ = fixture()
        fixed = t.fixed
        x = y.copy()
        x[2:, : fixed[0]] += 0.02
        x[2:, fixed[0] + 1] -= 0.04
        m = evaluate.metrics(t, x, y)
        self.assertEqual(m["down_mm"], 0.0)
        self.assertGreater(m["mm"], 0.0)
        self.assertEqual(m["tips_mm"], 0.0)
        self.assertEqual(m["down_edge_mm"], 0.0)
        x[2:] = y[2:] + np.array([0.04, 0, 0])
        x[:, fixed] = y[:, fixed]
        q = evaluate.metrics(t, x, y)
        self.assertAlmostEqual(q["down_mm"], 40.0)
        self.assertAlmostEqual(q["down_response_mm"], 0.0)
        self.assertAlmostEqual(q["down_edge_mm"], 0.0)
        self.assertGreater(q["edge_mm"], 0.0)

    def test_input_zeros_and_scalar_shapes(self):
        t, y, meta = fixture()
        j = models.masked_index(t)
        u = mask(t, j)
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "visible/000.npz"
            row = {
                "key": "000",
                "visible": data.deposit(
                    path, start=u.start, driver=u.driver, observed=u.observed
                ),
            }
            v = data.inputs(folder, meta, row, "visible")
            self.assertFalse(v.start[:, j].any())
            for x in (u, t):
                changed = t.start.copy()
                row["visible"] = data.deposit(
                    path, start=changed, driver=x.driver, observed=x.observed
                )
                with self.assertRaises(ValueError):
                    data.inputs(folder, meta, row, "visible")
            row["scalar"] = {
                "axis_x": data.deposit(
                    folder / "scalar/axis_x/000.npz", reading=y[1, j]
                )
            }
            with self.assertRaises(ValueError):
                data.observation(folder, row, "axis_x")
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "differs"):
                data.inputs(folder, meta, row, "visible")
        driver = t.driver.copy()
        driver[20, j, 1:] = y[20, j]
        with self.assertRaises(ValueError):
            replace(t, driver=driver)

    def test_prefix_detector_and_validation(self):
        t, y, _ = fixture()

        def bad(u):
            z = u.driver[:, :, 1:].copy()
            z[-1] += u.driver[-1, :, 1:]
            return {"k": z}, {}

        with self.assertRaises(AssertionError):
            forecast.prefix(t, bad, bad(t)[0])
        unstable = y.copy()
        unstable[2:, 6] = np.inf
        got = {"k": unstable}
        self.assertEqual(forecast.validate(t, got, ["k"]), {"k": "unstable"})
        self.assertFalse(got)
        changed = y.copy()
        changed[:, t.fixed] += 0.01
        with self.assertRaises(ValueError):
            forecast.validate(t, {"k": changed}, ["k"])

    def test_entire_pass_requires_all_recipes(self):
        phases = forecast.phases()
        total = functools.reduce(operator.iadd, phases.values(), [])
        self.assertCountEqual(total, models.methods())
        self.assertEqual(len(total), len(set(total)))
        self.assertEqual(phases["visible"], list(models.MASKED))
        self.assertEqual(forecast.previous("full"), models.SCALAR[-1])
        self.assertEqual(forecast.previous("neural"), "full")
        with tempfile.TemporaryDirectory() as p:
            path = Path(p)
            dump(path / "predictions/visible/seal.json", {"example": 2})
            self.assertEqual(
                forecast.predecessor(path, "axis_x"),
                digest(path / "predictions/visible/seal.json"),
            )
            self.assertIsNone(forecast.predecessor(path, "visible"))
