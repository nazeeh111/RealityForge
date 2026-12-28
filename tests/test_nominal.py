"""Cross-check the distributed controlled example with the native simulator."""

import json
import unittest
from pathlib import Path

import numpy as np

from benchmarks.metrics import score
from forge.lab import replay
from forge.serve import assets
from forge.support import Fixture


class HiddenFixture(unittest.TestCase):
    def test_playback(self):
        d = json.loads(Path("web/fixture.json").read_text())
        self.assertEqual(d["source"]["kind"], "simulation")
        self.assertEqual(d["source"]["calibration_count"], 3)
        self.assertEqual(
            {m["surface"] for m in d["world"]["members"]}, {"none", "plane", "ball"}
        )
        t, p = replay(d)
        y = np.array(d["observation"])
        r = score(t, p, y)
        self.assertAlmostEqual(r["mm"], d["metrics"]["mm"], places=7)
        self.assertIn("/fixture.json", assets())
        self.assertIn("/probe.wasm", assets())
        self.assertEqual(t.fixed, [0, 1, 12])
        self.assertTrue(np.allclose(p[:2], y[:2]))

    def test_assumptions(self):
        with self.assertRaises(ValueError):
            Fixture(0.1, [1, 0], 0.04)
        with self.assertRaises(ValueError):
            Fixture(0.1, [1, 2, 3], 0.0)
