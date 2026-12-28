"""Run the endpoint export path offline. No source captures needed."""

import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from forge.endpoint import MENUS, forecast
from forge.endpoint_lab import RULE, boundary, build, overlay
from forge.lab import replay
from forge.mjcf import export
from forge.world import Trial
from scripts.score_replication import write_report


def small_trial(n=9):
    q = np.linspace(-1, 1, n)
    pose = np.array([q * 0.4, q**3 * 0.05, 0.32 + q**2 * 0.12]).T
    y = np.repeat(pose[None], 22, 0)
    y[1:, 0, 2] += np.linspace(0.001, 0.1, len(y) - 1)
    y[4:, -1, 0] += np.linspace(0, -0.19, len(y) - 4)
    return Trial.measured([list(range(n))], [0, n - 1], y, 1.0 / 30.0), y


class Portable(unittest.TestCase):
    def test_saved_world_and_scored_neighbors(self):
        t, y = small_trial()
        heads = {"delay": np.zeros(43)}
        for menu in MENUS:
            heads[menu + "_direct"] = np.zeros(52)
            heads[menu + "_transfer"] = np.zeros(60)
        x, errors, _ = forecast(t, heads)
        self.assertFalse(errors)
        doc = build(t)
        self.assertNotIn("observation", doc)
        self.assertNotIn("hybrid", doc)
        saved, u = replay(json.loads(json.dumps(doc)))
        np.testing.assert_array_equal(saved.free, np.arange(1, 8))
        np.testing.assert_allclose(u, x[RULE], atol=1.0e-10, rtol=0)
        alt = y.copy()
        alt[2:, 1, :] += 0.15
        a = overlay(t, y, "hold", {})
        b = overlay(t, alt, "hold", {})
        self.assertEqual(a["hybrid"], b["hybrid"])
        self.assertNotEqual(a["metrics"]["mm"], b["metrics"]["mm"])
        doc["world"]["drift"] = "unknown"
        with self.assertRaisesRegex(ValueError, "correction"):
            replay(doc)

    def test_fixed_tangent_export(self):
        t, _ = small_trial()
        doc = build(t)
        m = doc["world"]["members"][2]
        guided = boundary(t, m)
        self.assertEqual(guided.fixed, [0, 1, 7, 8])
        self.assertEqual(t.fixed, [0, 8])
        xml = ElementTree.fromstring(export(doc, index=2))
        keys = xml.findall("keyframe/key")
        self.assertEqual(len(keys), len(t.driver))
        for index, frame in enumerate(keys):
            pins = np.fromstring(frame.get("mpos"), sep=" ").reshape(-1, 3)
            np.testing.assert_allclose(pins, guided.driver[index, guided.fixed, 1:])
        t.driver[10:, 0] = 0
        self.assertEqual(boundary(t, m).driver[10:, 1, 0].sum(), 0.0)
        doc["trial"] = t.to_dict()
        with self.assertRaisesRegex(ValueError, "Changing grip"):
            export(doc, index=2)

    def test_numpy_rank_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "decision.json"
            d = {"rank": np.int64(13), "passed": False, "gain_mm": -1.06}
            write_report(path, d)
            self.assertIsInstance(d["rank"], np.integer)
            self.assertEqual(json.loads(path.read_text()), d)
            for value in (True, 0, 3.7, np.int64(83)):
                with self.assertRaises(ValueError):
                    write_report(path, {"rank": value})
