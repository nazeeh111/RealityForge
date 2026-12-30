"""Check the private comparison format with actual native and WebAssembly runs."""

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from forge.instrument import export, verify
from forge.lab import replay
from forge.sources import ROOT


@unittest.skipUnless(
    shutil.which("node"), "Compare native replays to the Node WebAssembly engine"
)
class Instrument(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(
            ["make", "-f", "native/banks.mk", "banks"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "comparison.json"
            subprocess.run(
                ["node", "tests/banks.cjs", "web/example.json", str(dest)],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            cls.doc = json.loads(dest.read_text())

    def test_native_verification_and_export(self):
        d = self.doc
        move = verify(d)
        self.assertEqual(move, 6)
        self.assertNotIn("observation", d["table"]["reset"])
        self.assertEqual(len(d["table"]["reset"]["driver"]), 2)
        world = export(d["table"], move)
        t, x = replay(world)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x.shape, (321, 16, 3))
        self.assertEqual(t.fixed, [0, 1, 9, 10])
        self.assertNotIn("observation", world)
        np.testing.assert_allclose(
            (x[-1, 0] - x[1, 0]) * 1000, d["table"]["moves"][move]["delta"], atol=1.0e-7
        )

    def test_abstention_and_equality(self):
        d = copy.deepcopy(self.doc)
        d["answer"] = None
        self.assertIsNone(verify(d))
        d["answer"] = {"value": 8000.0, "source": "manual", "move": None}
        self.assertIsNone(verify(d))
        d["answer"] = {
            "value": d["policy"]["cut"],
            "source": "manual",
            "move": d["policy"]["no"],
        }
        self.assertEqual(verify(d), 1)

    def test_corruption(self):
        for edit in [
            ("policy", "fixed", 1.0),
            ("policy", "yes", 7),
            ("policy", "measure", False),
            ("policy", "lower", 30.0),
            ("answer", "move", 1),
            ("answer", "value", 2000.0),
            ("options", "width", -1.0),
            ("options", "price", 1.0),
            ("options", "restrict", 99),
            ("table", "mark", 0),
            ("table", "steps", 0),
        ]:
            path, key, value = edit
            d = copy.deepcopy(self.doc)
            d[path][key] = value
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                verify(d)

    def test_replayed_features(self):
        for field in ("distance", "contact", "delta", "read", "frame", "axis"):
            d = copy.deepcopy(self.doc)
            v = d["table"][
                "queries" if field in ("read", "frame", "axis") else "moves"
            ][0]
            if field in ("frame", "axis"):
                v[field] += 1
            else:
                v[field][0] += 4
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(d)
