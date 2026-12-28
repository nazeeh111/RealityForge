import tempfile
from pathlib import Path
import unittest

import numpy as np

from forge.capture import Capture, Rectified, convert, centroids, check_time


class CaptureChecks(unittest.TestCase):
    def setUp(self):
        self.rig = Rectified(120.0, 0.1, 80.0, 60.0, 160, 120)
        self.cal = {"label": "test", "chains": [[0, 1, 2]], "grips": [0, 2]}

    def test_disparity(self):
        l = np.array([[[82.0, 73.0], [71.0, 56.0], [92.0, 52.0]]])
        r = l - [12.0, 0.0]
        x, info = self.rig.triangulate(l, r)
        np.testing.assert_allclose(x[..., 1], 1.0)
        self.assertAlmostEqual(
            info["worst_depth_sigma_mm"], 1000 * 0.5 * np.sqrt(2) / 12
        )
        for bad in (l, l + [5, 0], r + [0, 2], r + [-180, 0]):
            with self.assertRaises(ValueError):
                self.rig.triangulate(l, bad)

    def test_no_resampling(self):
        for a in ([0, 0.01, 0.03], [0, 0.02, 0.02], [0, 0.01, float("nan")]):
            with self.assertRaises(ValueError):
                check_time(a)

    def test_color(self):
        x = np.zeros((120, 160, 3), np.uint8)
        palette = np.eye(3) * 255
        for i, color in enumerate(palette):
            x[44:47, 69 + 20 * i : 72 + 20 * i] = color
        self.assertEqual(
            centroids(x, palette).tolist(), [[70.0, 45.0], [90.0, 45.0], [110.0, 45.0]]
        )
        x[50, 70] = palette[0]
        with self.assertRaises(ValueError):
            centroids(x, palette)

    def test_metric_csv(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "q.csv"
            file.write_text(
                "time_s,0.x,0.y,0.z,1.x,1.y,1.z,2.x,2.y,2.z\n"
                + "".join(f"{k * 0.01},0,0,0,.1,0,0,.2,0,0\n" for k in range(10))
            )
            a = convert(self.cal, file)
            self.assertEqual(a.label, "test")
            self.assertEqual(a.quality()["shortest_edge_mm"], 100.0)
            np.testing.assert_array_equal(Capture.parse(a.to_dict()).xyz, a.xyz)

    def test_png_rig(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("PNG import requires Pillow")
        cs = (np.eye(3) * 255).astype(np.uint8)
        cal = dict(self.cal, rig=vars(self.rig), markers=dict(colors=cs.tolist()))
        with tempfile.TemporaryDirectory() as tmp:
            l, r = Path(tmp) / "l", Path(tmp) / "r"
            for j, p in enumerate((l, r)):
                p.mkdir()
                lines = ["time_s,file"]
                for f in range(4):
                    x = np.zeros((120, 160, 3), dtype=np.uint8)
                    for i, c in enumerate(cs):
                        h = 62 + i * 18 + f - j * 12
                        x[39:42, h - 1 : h + 2] = c
                    Image.fromarray(x).save(p / f"{f}.png")
                    lines.append(f"{f * 0.01},{f}.png")
                (p / "times.csv").write_text("\n".join(lines))
            result = convert(cal, l, r)
            np.testing.assert_allclose(result.xyz[:, :, 1], 1.0)
            Image.new("RGB", (159, 120)).save(r / "1.png")
            with self.assertRaisesRegex(ValueError, "calibration size"):
                convert(cal, l, r)
