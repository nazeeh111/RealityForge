"""Portable inputs and replay data do not depend on a local web server."""

import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from forge import optical, table
from forge.planar import solve
from forge.sources import ROOT
from scripts import table_lab


class TableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/planar.mk", "board"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        cls.doc = table.demo()

    def test_program_contract(self):
        t, law = table.parse(self.doc["program"])
        x, _ = solve(t, law)
        self.assertEqual(x.shape, (100, 4, 16, 2))
        with self.assertRaises(ValueError):
            table.parse(self.doc)
        with self.assertRaises(ValueError):
            table.parse({**self.doc["program"], "truth": self.doc["observations"]})
        with self.assertRaises(ValueError):
            table.parse({**self.doc["program"], "dt": 0.2})
        self.assertEqual(table.program(t, law), self.doc["program"])
        self.assertTrue(np.abs(np.array(self.doc["observations"]) - x).max() > 0.01)

    def test_capture_and_sparse_requests(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            p = Path(folder) / "capture.csv"
            t, _ = table.parse(self.doc["program"])
            y = np.array(self.doc["observations"])
            table.write_tracks(p, y, t.angle)
            made, ref, has_angles = table.read_capture(p)
            np.testing.assert_array_equal(made.angle, t.angle)
            self.assertTrue(has_angles)
            np.testing.assert_array_equal(ref, y)
            rows = p.read_text().splitlines()
            data = [
                s
                for s in rows[1:]
                if int(s.split(",")[0]) < 2 or s.split(",")[2] in ("0", "15")
            ]
            p.write_text("\n".join([rows[0], *reversed(data)]))
            made, ref, _ = table.read_capture(p)
            self.assertIsNone(ref)
            np.testing.assert_array_equal(made.ends, t.ends)
            np.testing.assert_array_equal(made.start, t.start)
            p.write_text("\n".join([*rows, rows[1]]))
            with self.assertRaises(ValueError):
                table.read_capture(p)
            p.write_text("\n".join(rows[:-1]))
            with self.assertRaises(ValueError):
                table.read_capture(p)
            p.write_text("\n".join([rows[0], *data]).replace(",0,0,0.", ",0,0,nan", 1))
            with self.assertRaises(ValueError):
                table.read_capture(p)

    def test_camera_targets(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            p = Path(folder) / "uv.csv"
            xy = (
                np.array(np.meshgrid([0.1, 0.2, 0.9], [0.2, 0.5, 0.7])).reshape(2, -1).T
            )
            target = np.array(
                [
                    [3.0, 502.0],
                    [500.0, 1.0],
                    [0.2, -250.0],
                    [60.0, 10.0],
                    [2.0, 1.0],
                    [-2.0, 5.0],
                ]
            )
            v = optical.design(xy) @ target
            np.savetxt(
                p,
                np.column_stack([xy, v]),
                delimiter=",",
                header="x_m,y_m,u_px,v_px",
                comments="",
            )
            model, rms = table.camera(p, 800, 600)
            np.testing.assert_allclose(model, target / [800, 600], atol=1.0e-12)
            self.assertLess(rms, 1.0e-9)
            with self.assertRaises(ValueError):
                table.camera(p, 80, 80)
            np.savetxt(
                p,
                np.tile(np.array([[1.0, 2.0, 10.0, 20.0]]), (9, 1)),
                delimiter=",",
                header="x_m,y_m,u_px,v_px",
                comments="",
            )
            with self.assertRaises(ValueError):
                table.camera(p, 800, 600)

    def test_static_public_page(self):
        # Trigonometric roundoff varies across platforms. Test the
        # checked-in byte bundle separately from numerical parity.
        raw = table_lab.WEB.joinpath("example.js").read_text()
        stored = json.loads(raw.splitlines()[0].split("=", 1)[1].removesuffix(";"))
        self.assertEqual(stored["kind"], "synthetic")
        np.testing.assert_allclose(
            stored["observations"], self.doc["observations"], rtol=0.0, atol=2.0e-6
        )
        rendered = table_lab.page(stored)
        self.assertEqual((ROOT / "CableTable.html").read_text(), rendered)
        self.assertNotIn("script src=", rendered)
        self.assertNotIn("url(../", rendered)
        self.assertNotIn("20261021_", rendered)
        self.assertNotIn("/Users/", rendered)
        self.assertNotIn("</script", table_lab.safe({"bad": "</script><img>"}))
        self.assertEqual(
            table_lab.WEB.joinpath("example.js").read_text(),
            table_lab.assets(stored, None),
        )
        parsed = json.loads(table.encoded(self.doc))
        self.assertEqual(parsed["kind"], "synthetic")
