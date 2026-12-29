"""Local patch tracking with no privileged track or camera input."""

import subprocess
import unittest

import numpy as np

from forge import patch
from forge.sources import ROOT


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/patch.mk", "patch"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )

    def test_translated_features_and_blank_frames(self):
        y, x = np.ogrid[:277, :442]
        centers = np.array([[75.0, 91.0], [312.0, 156.0]])
        r = np.minimum((x - 75) ** 2 + (y - 91) ** 2, (x - 312) ** 2 + (y - 156) ** 2)
        gray = np.where(r < 9**2, 38.0, 216.0).astype(np.uint8)
        gray[146:162, 313:318] = 129
        second = np.roll(gray, (4, -7), (0, 1))
        result = patch.track(gray, second, centers)
        np.testing.assert_array_equal(result[:, 6], 0)
        np.testing.assert_allclose(result[:, :2], centers + [-7, 4], rtol=0.0, atol=0.4)
        hidden = patch.track(gray, np.full_like(gray, 212), centers)
        self.assertTrue((hidden[:, 6] != 0).all())
        edge = patch.track(gray, second, [[0.2, 5.0]])
        self.assertTrue(edge[0, 6])
        with self.assertRaises(ValueError):
            patch.track(gray, second, centers, search=1000.0)
        with self.assertRaises(ValueError):
            patch.track(gray, second, [[np.nan, 3.0]])
