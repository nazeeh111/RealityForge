"""Test reconstruction through the portable interface and the two simulators."""

import json
import shutil
import subprocess
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from forge.capture import Capture
from forge.lab import example, reconstruct_capture, replay
from forge.mjcf import export
from forge.planning import robust_probe
from forge.serve import assets
from scripts.bundle import bundle


class Laboratory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = example()

    def test_portable(self):
        doc = self.doc
        trial, p = replay(doc)
        self.assertEqual(p.shape, (321, 16, 3))
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(
            p[:, trial.fixed], trial.driver[:, trial.fixed, 1:], atol=1e-11
        )
        self.assertEqual(bundle(), Path("RealityForge.html").read_text())
        self.assertEqual(
            json.loads(Path("web/example.json").read_text())["source"]["kind"],
            "simulation",
        )
        for name in assets():
            self.assertFalse("work" in name or ".." in name or "/.git" in name)

    def test_import_no_future(self):
        t = self.doc["trial"]
        cap = Capture(
            "trial",
            t["chains"],
            [0, 1, 9, 10],
            t["dt"],
            np.array(self.doc["observation"]),
            {"kind": "simulation"},
        )
        a = reconstruct_capture(cap, [])
        cap.xyz[5:, 6, 2] = 2.1
        b = reconstruct_capture(cap, [])
        self.assertEqual(a["world"], b["world"])
        np.testing.assert_array_equal(replay(a)[1], replay(b)[1])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            reconstruct_capture(cap, [cap, cap, cap])

    def test_export_has_no_free_responses(self):
        xml = export(self.doc)
        root = ET.fromstring(xml)
        keys = root.findall("keyframe/key")
        self.assertEqual(len(keys), 321)
        self.assertIn("qpos", keys[0].attrib)
        self.assertTrue(
            all(set(k.attrib) == {"name", "time", "mpos"} for k in keys[2:])
        )
        deltas = json.loads(json.dumps(self.doc))
        deltas["observation"][67][3][0] += 4.3
        self.assertEqual(xml, export(deltas))
        deltas["trial"]["driver"][-1][1] = [0, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, "Changing grip"):
            export(deltas)

    @unittest.skipUnless(shutil.which("node"), "Node is optional")
    def test_minimax_consistency(self):
        rng = np.random.default_rng(412)
        cases = []
        for _ in range(48):
            w = rng.dirichlet(np.ones(4))
            c = rng.uniform(1.0, 200.0, (8, 4))
            z = rng.normal(0, 20, (15, 4))
            cases.append([w.tolist(), c.tolist(), z.tolist()])
        code = """const F=require('./web/kernel.js');require('./web/experiment.js');
          const cases=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
          console.log(JSON.stringify(cases.map(([w,c,z])=>F.protectedReading(w,c,z.map(read=>({read})))?.value||0)));"""
        protected = json.loads(
            subprocess.check_output(
                ["node", "-e", code], input=json.dumps(cases), text=True
            )
        )
        for args, observed in zip(cases, protected):
            ref = robust_probe(*args, noise=6, bias=12)[2]
            self.assertAlmostEqual(observed, ref, places=8)
