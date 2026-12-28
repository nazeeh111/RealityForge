"""Exercises the blind exchange and the reserved-action addendum without any data downloads."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.fixture_data import PROGRAMS, action, specimens
from forge.capture import Capture
from forge.prospective import open_input, sealed_input
from scripts.replication import METHODS, PREDICTOR, SINGLE, summarize


class BlindTest(unittest.TestCase):
    def setUp(self):
        t = action(next(specimens(371, 1)), PROGRAMS[0])
        x = np.repeat(t.start[1:2], 500, axis=0)
        x[:, 3, 2] += np.arange(500) * 1.0e-5

        def take(i):
            a = x.copy()
            a[:, 0, 0] += i * 0.001
            return Capture(
                "private",
                t.chains,
                t.fixed,
                0.01,
                a,
                {"kind": "private", "hint": "secret"},
            ).to_dict()

        self.cal = [take(i) for i in range(8)]
        self.test = take(8)

    def test_blind_handoff(self):
        a = sealed_input(self.cal, self.test)
        self.assertNotIn("secret", str(a))
        self.assertNotIn("private", str(a))
        self.test["xyz"][76][4][1] += 0.9
        b = sealed_input(self.cal, self.test)
        self.assertEqual(a, b)
        t, cs = open_input(b)
        self.assertEqual(len(cs), 8)
        self.assertEqual(t.start.shape[0], 2)
        b["trial"]["driver"][76][4] = [1, 1.0, 1.0, 1.0]
        with self.assertRaisesRegex(ValueError, "fixed"):
            open_input(b)

    def test_future_rejected(self):
        with self.assertRaisesRegex(ValueError, "shared"):
            sealed_input(self.cal, self.cal[0])
        a = sealed_input(self.cal, self.test)
        a["trial"]["tomorrow"] = self.test["xyz"]
        with self.assertRaises(ValueError):
            open_input(a)
        a = sealed_input(self.cal, self.test)
        a["calibration"][0]["source"]["derived_from_test"] = True
        with self.assertRaises(ValueError):
            open_input(a)

    def test_action_comparison(self):
        roster = [{"key": str(i), "chunk": i // 2} for i in range(8)]
        rows = [
            {
                "key": x["key"],
                "chunk": x["chunk"],
                "method": m,
                "mm": 12 if m == PREDICTOR else 15 if m in SINGLE else 14,
                "trigger_mm": 2,
                "online_mm": 4,
            }
            for x in roster
            for m in METHODS
        ]
        self.assertTrue(summarize(rows, roster, 0)[0]["passed"])
        self.assertFalse(summarize(rows, roster, 1)[0]["passed"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1], roster, 0)
        for r in rows:
            if r["method"] == "affine":
                r["mm"] = 8
        self.assertFalse(summarize(rows, roster, 0)[0]["passed"])
