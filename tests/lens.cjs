"use strict";
const assert = require("node:assert/strict"),
  fs = require("node:fs");
require("../web/table/example.js");
require("../web/table/core.js");
require("../web/table/reader.js");
require("../web/table/lens.js");
const K = RF_TABLE,
  F = K.measurement;
const run = K.engine(Buffer.from(RF_BUCKLE_WASM, "base64"));
const w = [0.05, 0.23, 0.41, 0.31],
  first = 5,
  sigma = 4;
const frames = 26;
const paths = w.map((_, m) =>
  Array.from({ length: frames }, (_, t) => [
    Array.from({ length: 16 }, (_, j) => {
      const v = t < first ? 0 : 0.005 * Math.sin((Math.PI * j) / 15);
      const x = 0.03 * j + v * (m + 1) * Math.cos(j * t * 0.24);
      let y = v * (m - 2) * Math.sin(t * 0.21 + j * 0.36);
      if (j === 11 && t === 10) y += 0.03 * (1.5 - m);
      return [x, y];
    }),
  ]),
);
const result = F.rank(paths, w, first, sigma);
let candidate = { gain: -1 };
// Direct space-time covariance in output coordinates, independent of
// the production reverse cumulative Gram calculation.
for (let t = first; t < frames - 1; t++)
  for (const j of F.sites) {
    const c = result.center[t][0],
      d = K.diff(c[j + 1], c[j - 1]),
      u = [-d[1] / Math.hypot(...d), d[0] / Math.hypot(...d)];
    const z = paths.map((a) => {
      const x = K.diff(a[t][0][j], c[j]);
      return 1000 * (u[0] * x[0] + u[1] * x[1]);
    });
    const divisor = sigma * sigma + K.sum(z.map((x, i) => x * x * w[i]));
    let gain = 0;
    for (let k = t + 1; k < frames; k++)
      for (const node of F.targets)
        for (let axis = 0; axis < 2; axis++) {
          const mu = result.center[k][0][node][axis];
          const dot = K.sum(
            paths.map(
              (a, i) => w[i] * z[i] * 1000 * (a[k][0][node][axis] - mu),
            ),
          );
          gain += (dot * dot) / divisor;
        }
    if (gain > candidate.gain) candidate = { gain, j, t };
  }
const b = result.best;
assert.equal(b.node, candidate.j);
assert.equal(b.tick, candidate.t);
assert(Math.abs(b.gain - candidate.gain) < 1e-6);
assert(result.expected < result.rms);
const positive = F.update(result, b.offset[0]),
  negative = F.update(result, b.offset[3]);
assert.deepEqual(
  positive.response.slice(0, b.tick + 1),
  result.center.slice(0, b.tick + 1),
);
assert.notDeepEqual(positive.response.at(-1), negative.response.at(-1));
assert(positive.info.weights[0] > w[0]);
const impossible = F.update(result, 120);
assert(impossible.info.incompatible);
assert.deepEqual(impossible.response, result.center);
assert.deepEqual(impossible.info.weights, w);
assert.throws(() => F.update(result, Infinity));
assert.throws(() => F.update(result, 120.001));
const split = [-1, 1].map((side) =>
  Array.from({ length: 20 }, (_, t) => [
    Array.from({ length: 16 }, (_, j) => [
      j / 15,
      t < 13 ? 0 : side * 0.3 * Math.sin((Math.PI * j) / 15),
    ]),
  ]),
);
assert.throws(() => F.rank(split, [0.5, 0.5], 13, 4), /ruler/);
assert.throws(() =>
  F.rank(
    w.map(() => paths[0]),
    w,
    first,
    sigma,
  ),
);
const screen = { screen: ([x, y]) => [30 + 956 * x, 780 - 956 * y] };
for (const z of [-22.1, 0, 29.6])
  assert(Math.abs(F.project(screen, b, F.mark(screen, b, z)) - z) < 1e-8);
if (process.argv[2]) {
  const doc = K.session(JSON.parse(fs.readFileSync(process.argv[2], "utf8")));
  const trial = F.plan(doc.program, doc.identification, doc.capture.ppm, run);
  const update = F.update(trial, trial.best.offset[0]);
  assert.deepEqual(
    update.response.slice(0, trial.best.tick + 1),
    trial.center.slice(0, trial.best.tick + 1),
  );
  assert(update.info.maximum.mm > 0);
  console.log(
    "Single reading",
    trial.best.node,
    trial.best.tick,
    "prior and linear expected RMS",
    trial.rms,
    trial.expected,
    "mm",
  );
}
console.log(
  "Direct covariance and compact planner agree at node",
  b.node,
  "tick",
  b.tick,
  "invalid reading rejected",
);
