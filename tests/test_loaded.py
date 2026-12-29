"""Portable use, disclosure boundaries and conditional starts."""

from __future__ import annotations

import csv
import json
import subprocess
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.io import read
from forge import boundary, loaded
from forge.capture import Capture
from forge.partial import Paired
from forge.sources import ROOT
from scripts.loaded_lab import harness


class ModelInterface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/beam.mk"], cwd=ROOT, capture_output=True, check=True
        )
        cls.demo = read(ROOT / "web/beam.json")
        cls.paired = {k: v for k, v in cls.demo.items() if k != "observation"}
        cls.t, _p = loaded.distribution(cls.paired)
        cls.example = Capture(
            "Simulated",
            cls.t.chains,
            cls.t.fixed,
            cls.t.dt,
            np.asarray(cls.demo["observation"]),
            {"kind": "simulation"},
        )

    def test_masked_rebuild(self):
        cap = self.example
        source = loaded.redact(cap, 6)
        altered = cap.xyz.copy()
        altered[:, 6] = 0.91
        altered[2:, self.t.free] += 0.02
        other = loaded.redact(replace(cap, xyz=altered), 6)
        self.assertEqual(json.dumps(source), json.dumps(other))
        self.assertFalse(np.asarray(source["trial"]["start"])[:, 6].any())
        self.assertNotIn("observation", source)
        cal = [harness(x, 45) for x in [0.3, 0.8, 1.7]]
        prior = Paired.fit([c.trial() for c in cal], [c.xyz for c in cal])
        a, b = loaded.complete(source, prior), loaded.complete(other, prior)
        self.assertEqual(a, b)
        t, x, _ = loaded.replay(a)
        self.assertFalse(t.observed[:, 6].any())
        self.assertTrue(np.isfinite(x).all())
        changed = deepcopy(source)
        changed["trial"]["start"][1][6][2] = 0.01
        with self.assertRaises(ValueError):
            loaded.complete(changed, prior)

    def test_blank_cells_and_future_data_refusal(self):
        with tempfile.TemporaryDirectory() as root:
            for name, t in [("filled", self.t), ("original", self.example.trial())]:
                folder = Path(root) / name
                boundary.export(t, folder, "Experiment")
                spec = read(folder / "layout.json")
                with (folder / "samples.csv").open() as f:
                    data = list(csv.reader(f))
                doc = boundary.build(spec, iter(data))
                u = loaded.Trial.parse(doc["trial"])
                np.testing.assert_array_equal(u.start[u.observed], t.start[t.observed])
                np.testing.assert_array_equal(u.driver, t.driver)
                self.assertEqual(
                    doc["format"], loaded.BLIND if name == "filled" else loaded.FORMAT
                )
                self.assertFalse(u.start[~u.observed].any())
                data[3][1:4] = ["0", "0", "0"]
                with self.assertRaisesRegex(ValueError, "future free"):
                    boundary.build(spec, iter(data))
                data[3][1:4] = ["", "", ""]
                data[2][1:4] = ["0", "", "0"]
                with self.assertRaisesRegex(ValueError, "all three axes"):
                    boundary.build(spec, iter(data))

    def test_adapt_once(self):
        t, p = loaded.distribution(self.paired)
        v, gain = p.proposal()
        reading = (v @ p.mean[1]) * 1000 + 1.5
        updated = loaded.update(self.paired, reading)
        u, q = loaded.distribution(updated)
        self.assertAlmostEqual(np.trace(p.cov) - np.trace(q.cov), gain, places=14)
        self.assertFalse(np.allclose(q.mean, p.mean))
        np.testing.assert_array_equal(t.start[t.observed], u.start[u.observed])
        np.testing.assert_array_equal(u.driver, t.driver)
        self.assertFalse(u.observed[1, 6])
        self.assertNotIn("observation", updated)
        with self.assertRaises(ValueError):
            loaded.update(updated, reading)
        with self.assertRaises(ValueError):
            loaded.update(self.demo, reading)
        invalid = deepcopy(updated)
        invalid["completion"]["points"][3][0][0] += 0.001
        with self.assertRaises(ValueError):
            loaded.distribution(invalid)

    def test_unsupplied_motion_cannot_be_scored(self):
        cap = self.example
        altered = cap.xyz.copy()
        altered[-1, 2] += 0.003
        with self.assertRaises(ValueError):
            loaded.compare(self.paired, replace(cap, xyz=altered))
        altered = cap.xyz.copy()
        altered[0, 7] += 0.003
        with self.assertRaises(ValueError):
            loaded.session(self.paired, replace(cap, xyz=altered))
        observed = loaded.compare(self.paired, cap)
        self.assertGreater(observed["downstream_mm"], 0)
        self.assertGreater(observed["generated_start_mm"], 0)
        self.assertEqual(loaded.camera(self.demo), loaded.camera(self.paired))

    def test_file_safety_and_nonzero_roles(self):
        with tempfile.TemporaryDirectory() as q:
            file = Path(q) / "test.json"
            loaded.write(file, self.paired)
            with self.assertRaises(FileExistsError):
                loaded.write(file, self.demo)
            self.assertEqual(read(file), self.paired)
        p = deepcopy(self.paired)
        p["trial"]["driver"][9][7][2] = 0.001
        with self.assertRaises(ValueError):
            loaded.replay(p)
        p = deepcopy(self.paired)
        p["trial"]["frame"] = [2, 10]
        with self.assertRaises(ValueError):
            loaded.replay(p)
        p = deepcopy(self.paired)
        p["lengths"][4] = 0.0
        with self.assertRaises(ValueError):
            loaded.replay(p)
