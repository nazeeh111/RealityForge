"""Replay controls, sensor custody and numerical verification."""

import json
import shutil
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from forge.lab import replay
from forge.repeat import compare, frozen, verify
from forge.sources import ROOT


class Repeat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        d = json.loads((ROOT / "web/example.json").read_text())
        cls.world = frozen(d)
        t = cls.world["trial"]
        cls.capture = {
            "format": "realityforge.capture/1",
            "label": "Synthetic",
            "units": "m",
            "up": "z",
            "dt": t["dt"],
            "chains": t["chains"],
            "grips": [j for j, v in enumerate(t["driver"][0]) if v[0]],
            "source": {"kind": "simulation"},
            "xyz": d["observation"],
        }

    def test_matched_capture(self):
        packet, d = compare(self.world, self.capture)
        r = packet["report"]
        self.assertEqual(r["imputed"], 24)
        self.assertAlmostEqual(r["contributions"]["motion_mm"], 0.0)
        self.assertAlmostEqual(r["grip_max_mm"], 0.0)
        self.assertNotIn("observation", packet["program"])
        self.assertTrue(np.all(d["trial"]["observed"]))
        _, x = replay(d)
        e = np.linalg.norm(1000 * (x - np.array(self.capture["xyz"])), axis=2)
        self.assertAlmostEqual(e[2:, r["free"]].mean(), r["entries"][-1]["mm"])

    def test_suffix_does_not_change_model(self):
        altered = deepcopy(self.capture)
        for p in altered["xyz"][2:]:
            p[5][2] += 0.5
        first, left = compare(self.world, self.capture)
        second, right = compare(self.world, altered)
        self.assertNotEqual(first["report"]["entries"], second["report"]["entries"])
        for key in ("trial", "world"):
            self.assertEqual(left[key], right[key])

    def test_discrepancies_and_short_horizon(self):
        start = deepcopy(self.world)
        start["trial"]["driver"] = start["trial"]["driver"][:6]
        for v in start["trial"]["driver"][2:]:
            for j in self.capture["grips"]:
                v[j][1] += 0.003
        obs = {
            **self.capture,
            "xyz": (np.array(self.capture["xyz"][:6]) + [0, 0.01, 0]).tolist(),
        }
        p, _ = compare(start, obs)
        r = p["report"]
        self.assertAlmostEqual(r["travel_max_mm"], 3.0)
        self.assertAlmostEqual(r["grip_max_mm"], np.sqrt(109))
        self.assertIsNone(r["entries"][0]["change_mm"])
        self.assertAlmostEqual(sum(r["contributions"].values()), r["entries"][0]["mm"])

    def test_mismatch_and_corruption(self):
        for k, v in [
            ("dt", 0.015),
            ("grips", [0, 1]),
            ("up", "y"),
            ("xyz", self.capture["xyz"][:-1]),
        ]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                compare(self.world, {**self.capture, k: v})
        p, _ = compare(self.world, self.capture)
        f = deepcopy(p["report"])
        f["entries"][0]["edge_mm"] += 0.1
        with self.assertRaises(ValueError):
            verify(f, p["report"])

    @unittest.skipUnless(shutil.which("node"), "Check the packed WebAssembly replay")
    def test_two_implementations(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "example.json"
            subprocess.run(
                ["node", "tests/repeat.cjs", str(out)],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            saved = json.loads(out.read_text())
            p, _ = compare(saved["program"], saved["capture"])
            verify(saved["report"], p["report"])
