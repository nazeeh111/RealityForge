"use strict";
const fs = require("node:fs"),
  assert = require("node:assert/strict"),
  path = require("node:path");
require("../web/table/example.js");
require("../web/table/core.js");
require("../web/table/stability.js");
const K = RF_TABLE;
const raw = fs.readFileSync("web/buckle.wasm"),
  orig = fs.readFileSync("web/planar.wasm");
assert.equal(raw.toString("base64"), RF_BUCKLE_WASM);
const run = K.engine(raw),
  simulate = K.engine(orig);
const demo = K.compression(),
  p = demo.program;
const sign = (side) => K.branch(p, [side]);
const a = K.diagnose(run, p, 0),
  b = K.diagnose(run, sign(-1), 0),
  flat = K.diagnose(run, sign(0), 0);
assert.equal(a.instability.count, 2);
assert(a.instability.check.gap > 250);
assert.equal(a.instability.check.node, b.instability.check.node);
assert.deepEqual(flat.output, simulate(sign(0)).output);
assert.deepEqual(run(p).output, a.output);
assert.deepEqual(K.session(JSON.parse(JSON.stringify(p))).program, p);
assert.throws(() => simulate(p));
for (const k of [2, -2, true, NaN])
  assert.throws(() => K.validate({ ...p, branch: [k] }));
assert.throws(() => K.validate({ ...p, dt: 1 }));
assert.throws(() => K.validate({ ...sign(0), dt: 0.1 }));
assert.equal(K.session(p).observations, null);
for (let t = 0; t < a.output.length; t++) {
  for (let j = 0; j < 16; j++) {
    const x = a.output[t][0][j],
      y = b.output[t][0][j];
    assert(Math.abs(x[0] - y[0]) < 1e-9 && Math.abs(x[1] + y[1]) < 1e-9);
  }
}
const qa = { ...p, ends: p.ends.slice(0, 32), turns: p.turns.slice(0, 32) };
assert.deepEqual(run(qa).output, a.output.slice(0, 32));
if (process.argv[2]) {
  const dest = process.argv[2];
  fs.mkdirSync(dest, { recursive: true });
  for (const [name, program] of [
    ["left", sign(1)],
    ["right", sign(-1)],
    ["flat", sign(0)],
  ]) {
    fs.writeFileSync(path.join(dest, name + ".json"), JSON.stringify(program));
    fs.writeFileSync(
      path.join(dest, name + ".csv"),
      K.csv(run(program).output),
    );
  }
}
console.log(
  "First split",
  a.instability.first,
  "sample",
  a.instability.check,
  "original stationary solution retained, both interactive directions valid",
);
