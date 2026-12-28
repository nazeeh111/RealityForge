"""Portability checks for the self-contained generated two-fork session."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from forge.observer import load_trace, observe_replay, program
from forge.serve import assets
from forge.world import Trial


class Observer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(Path("web/monitor.json").read_text())
        cls.t = Trial.parse(cls.document["trial"])
        cls.data = cls.document["monitor"]
        cls.model = program(cls.t, cls.data["fit"])
        cls.trace = np.asarray(cls.document["observation"])[:-1, cls.data["point"]]

    def test_private_fields_and_delayed_input(self):
        self.assertIn("/monitor.json", assets())
        self.assertEqual(self.document["source"]["kind"], "simulation")
        self.assertEqual(set(self.model["fit"]), {"slot", "weights", "gain", "head"})
        self.assertNotIn("observation", self.model)
        self.assertNotIn("monitor", self.model)
        t, a = observe_replay(self.model)
        _, b = observe_replay(self.model, self.trace)
        np.testing.assert_allclose(a, self.data["open"], atol=1.0e-10, rtol=0)
        np.testing.assert_allclose(b, self.data["assisted"], atol=1.0e-10, rtol=0)
        ids = self.data["score_ids"]
        self.assertNotIn(self.data["point"], ids)
        self.assertTrue(set(ids).issubset(t.free))
        self.assertGreater(np.max(np.abs(b - a)), 0.0001)
        np.testing.assert_array_equal(a[:3], b[:3])

    def test_signal_clock(self):
        with TemporaryDirectory() as loc:
            csv = Path(loc) / "input.csv"

            def record(times):
                rows = np.column_stack((times, self.trace))
                np.savetxt(
                    csv, rows, delimiter=",", header="time_s,x_m,y_m,z_m", comments=""
                )

            t = self.t.dt * np.arange(len(self.trace))
            record(t)
            np.testing.assert_array_equal(load_trace(csv, self.t), self.trace)
            record(t + 0.1)
            with self.assertRaisesRegex(ValueError, "penultimate"):
                load_trace(csv, self.t)
