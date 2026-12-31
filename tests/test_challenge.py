"""Native reproduction of two linked but independently reset support tests."""

import json
import shutil
import subprocess
import unittest
from copy import deepcopy

import numpy as np

from forge.challenge import consistent, verify
from forge.lab import replay
from forge.sources import ROOT


class Errors(unittest.TestCase):
    def test_closed_and_finite(self):
        self.assertEqual(consistent([[4, -5], [12, 3]], [0, 0], 5)["keep"], [0])
        for val in [float("nan"), float("inf"), True, -1, 1e6]:
            with self.assertRaises(ValueError):
                consistent([[1.0, 2.0]], [1.0, 2.0], val)


@unittest.skipUnless(shutil.which("node"), "WebAssembly replay requires Node")
class Shelf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        cls.docs = json.loads(
            subprocess.check_output(
                ["node", "tests/challenge.cjs", "", "-"],
                cwd=ROOT,
                stderr=subprocess.PIPE,
            )
        )
        if len(cls.docs) != 12:
            raise ValueError("Incomplete paired scenarios")

    def test_different_reset(self):
        for filename in ("0-demo", "1-follow", "1-confirm"):
            saved = self.docs[filename]
            item = saved["file"]
            result, world = verify(item)
            self.assertNotEqual(result["next"]["move"], item["move"])
            self.assertEqual(result["next"]["disjoint"], filename.startswith("1-"))
            self.assertEqual("observation" in world, filename != "1-confirm")
            if filename.startswith("1-"):
                self.assertFalse(result["before"]["keep"])
                self.assertEqual(result["after"]["keep"], [0, 1, 3])
                self.assertEqual(result["next"]["frame"], 112)
            np.testing.assert_allclose(
                replay(world)[1], replay(saved["world"])[1], rtol=0, atol=1.0e-8
            )
        for name in ["1-noFit", "1-reject"]:
            self.assertIsNone(verify(self.docs[name]["file"])[1])

    def test_changed_records(self):
        for group, key, value in [
            ("next", "frame", 111),
            ("next", "disjoint", False),
            ("follow", "live", []),
            ("follow", "change", [1.0, 2.0]),
            ("result", "before", {}),
            ("answer", "source", "manual"),
        ]:
            doc = deepcopy(self.docs["1-follow"]["file"])
            doc[group][key] = value
            with self.subTest(group=group, key=key), self.assertRaises(ValueError):
                verify(doc)
