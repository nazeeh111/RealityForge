"""Exact independent verification of the reachability calculation."""

import json
import shutil
import subprocess
import tempfile
import unittest
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

from forge.reach import norm_upper, read, squared, verify

ROOT = Path(__file__).resolve().parents[1]


class Reach(unittest.TestCase):
    def setUp(self):
        self.world = read(ROOT / "web/shape.json")
        self.proof = read(ROOT / "tests/fixtures/shape-check.json")

    def test_published_example(self):
        self.assertTrue(self.world["source"]["synthetic"])
        stats = verify(self.world, self.proof)
        self.assertEqual((stats["lower_mm"], stats["upper_mm"]), (0.979, 1.305))

    def test_untrusted_witnesses(self):
        mutations = [
            ("extension_percent", 6),
            ("radius_m", -0.001),
            ("upper_shift_m", [0, 200, 0]),
            ("interior_points", 14),
            ("minimum_error_um", 1150),
            ("witness_error_um", 1190),
            ("denominator", 1),
            ("vectors", [[0, 0, 0]] * 16),
            ("vectors", [[0, 0, 0]] * 15 + [[2 * 10**7, 0, 0]]),
            ("witness_m", [[0, 0, 0]] * 15),
        ]
        for name, v in mutations:
            with self.subTest(key=name), self.assertRaises(ValueError):
                verify(self.world, {**self.proof, name: v})
        d = deepcopy(self.world)
        d["shape_goal"] = d["trial"]["start"][1]
        with self.assertRaises(ValueError):
            verify(d, self.proof)

    def test_summary_binds_world(self):
        from benchmarks.io import digest
        from scripts.geometry_limits import load_world

        real, code = load_world(ROOT / "web/shape.json")
        self.assertEqual(digest(ROOT / "web/shape.json"), code)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "modified.json"
            real["label"] = "another scenario"
            path.write_text(json.dumps(real))
            other, updated = load_world(path)
            self.assertEqual(real, other)
            self.assertEqual(updated, digest(path))
            self.assertNotEqual(updated, code)

    def test_round_out(self):
        for row in ((0, 0, 0), (4, 0, 3), (0.001, 0.002, 0.003), (1e-9, 1e-23, 1)):
            v = tuple(Fraction(x) for x in row)
            up = norm_upper(v)
            self.assertGreaterEqual(up**2, squared(v))
            if up:
                self.assertLess((up - Fraction(1, 10**22)) ** 2, squared(v))

    @unittest.skipUnless(shutil.which("node"), "Additional JS solver integration")
    def test_oblique_short_and_long_cables(self):
        # Vary count, scales, same pose, rotated target and exact zero cap.
        js = r"""
const F=require("./web/kernel.js");
require("./web/reach.js");
for(const n of [6,9,19,48]){
  for(const k of [0,1,2,3]){
    const point=(i,a)=>[0.075*i,0.032*Math.sin(a+i),0.1*Math.cos(a-.7*i)];
    const x=F.indices(n,i=>point(i,0));
    const goal=F.indices(n,i=>point(i,k));
    const d={format:"realityforge.world/1",source:{kind:"depth"},units:"m",up:"z",world:{},trial:{
      start:[x,x],chains:[F.indices(n,i=>i)],
      driver:F.indices(12,()=>x.map((v,i)=>[+(i<2||i>=n-2),...v]))},shape_goal:goal};
    const proof=F.shapeCertificate(d,[0,.15,0,.002][k]);
    console.log(JSON.stringify([d,proof]));
  }
}
"""
        out = subprocess.check_output(["node", "-e", js], text=True, cwd=ROOT)
        pairs = [json.loads(s) for s in out.splitlines()]
        self.assertEqual(len(pairs), 16)
        for i, (world, proof) in enumerate(pairs):
            report = verify(world, proof)
            # The six-point alternative at 150 mm is reachable even though
            # the target changes. The witness places both interior points.
            if i % 4 == 0 or i == 1:
                self.assertEqual(report["lower_mm"], 0)
                self.assertLessEqual(report["upper_mm"], 0.001)
            else:
                self.assertGreater(report["lower_mm"], 0)


if __name__ == "__main__":
    unittest.main()
