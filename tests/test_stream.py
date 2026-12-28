"""Online stream boundaries. The optional C++ runner must answer before input continues."""

from __future__ import annotations

import csv
import io
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from benchmarks.io import read
from forge.capture import Capture
from forge.check_scan import assess
from forge.lab import csv_write
from forge.scan import forecast, log, paired, program, signal
from forge.sources import ROOT
from forge.stream import compile_model, frames, initialize, prefix
from scripts.stream_check import BINARY, audit


class WireStream(unittest.TestCase):
    def setUp(self):
        self.doc = read(ROOT / "web/scan.json")
        self.y = np.asarray(self.doc["observation"])
        self.t, self.g = program(self.doc)
        self.z = self.y[self.g.plan.index(self.t)]

    def test_config_has_no_drive_or_measurement_suffix(self):
        changed = deepcopy(self.doc)
        del changed["observation"]
        for row in changed["trial"]["driver"][2:]:
            for pt in row:
                if pt[0]:
                    pt[1] += 0.10
        self.assertEqual(compile_model(changed), compile_model(self.doc))
        self.assertEqual(prefix(changed), prefix(self.doc))
        self.assertNotEqual(list(frames(changed)), list(frames(self.doc)))
        with self.assertRaises(ValueError):
            initialize({**prefix(self.doc), "future": self.y.tolist()}, [])

    def test_committed_external_log(self):
        t = self.t
        reference = Capture(
            "Optical", t.chains, t.fixed, t.dt, self.y, {"kind": "synthetic"}
        )
        original = {k: v for k, v in self.doc.items() if k != "observation"}
        measured = self.z.copy()
        measured[:, 1] += 0.002
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "output.csv"
            csv_write(path, forecast(original, measured), t.dt)
            data = path.read_bytes()
        report = assess(original, measured, data, reference)
        self.assertAlmostEqual(report["sensor_reference_mean_mm"], 2.0)
        self.assertEqual(report["samples"], len(self.y) - 2)
        with self.assertRaises(ValueError):
            assess(original, self.z, data, reference)
        with self.assertRaises(ValueError):
            assess(original, measured, data.splitlines(keepends=True)[0], reference)
        with self.assertRaises(ValueError):
            assess(self.doc, self.z, data, reference)

    def test_time_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "sensor.csv"
            log(self.doc, p, self.y)
            np.testing.assert_array_equal(signal(self.doc, p), self.z)
            raw = p.read_text().splitlines()
            for row in ("2,6,0,0,0", "2,3,nan,0,0", "3,3,0,0,0"):
                p.write_text("\n".join([raw[0], row, *raw[2:]]) + "\n")
                with self.assertRaises(ValueError):
                    signal(self.doc, p)
        future = self.z.copy()
        future[80:] += 0.05
        a, b = forecast(self.doc, self.z), forecast(self.doc, future)
        np.testing.assert_array_equal(a[:83], b[:83])
        self.assertGreater(abs(a[83:] - b[83:]).max(), 0.001)
        wrong = self.y.copy()
        wrong[134, 0, 1] += 0.1
        with self.assertRaises(ValueError):
            paired(self.doc, wrong)

    @unittest.skipUnless(BINARY.exists(), "make -f native/stream.mk")
    def test_synchronous(self):
        result = audit(self.doc)
        for v in result.values():
            self.assertLess(v["peak_gap_m"], 1e-8)

    @unittest.skipUnless(BINARY.exists(), "make -f native/stream.mk")
    def test_reject_bad_tick_or_wrong_sensor(self):
        bad = list(frames(self.doc, self.z))
        self.assertEqual(len(bad[0].split()), 13)
        self.assertEqual(len(bad[1].split()), 18)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "fit.rfs"
            p.write_text(compile_model(self.doc))
            ticks = bad[1].split()
            for i, v in ((0, "9"), (13, "3"), (14, "4"), (17, "nan"), (2, "-200")):
                q = ticks.copy()
                q[i] = v
                reply = subprocess.run(
                    [str(BINARY), str(p)],
                    text=True,
                    check=False,
                    input=bad[0] + " ".join(q) + "\n",
                    capture_output=True,
                )
                self.assertNotEqual(reply.returncode, 0)
                self.assertEqual(len(list(csv.reader(io.StringIO(reply.stdout)))), 4)
                self.assertIn("Stream stopped", reply.stderr)


if __name__ == "__main__":
    unittest.main()
