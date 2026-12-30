// Independent finite-subset check of the angular minimax decision.
// Analytic projection cells in production. The oracle enumerates groups and
// intersects arcs of indistinguishability. No search step size is assumed.
"use strict";
const assert = require("node:assert/strict"),
  fs = require("node:fs"),
  path = require("node:path");
for (const part of ["example", "core", "stability", "reader", "choice"])
  require("../web/table/" + part + ".js");
const K = RF_TABLE,
  C = RF_CHOICE,
  wasm = fs.readFileSync("web/option.wasm");
const simulate = C.engine(wasm),
  solve = K.engine(wasm);
assert.equal(RF_OPTION_WASM, wasm.toString("base64"));
const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const almost = (a, b, tol = 1e-8) =>
  assert(Math.abs(a - b) <= tol, "different: " + a + " vs " + b);
function direct(sites, cost, noise) {
  const n = cost.length;
  // For an unserviceable set, a viable direction must separate some pair.
  // Compute its forbidden angles by intersection of pairwise arcs.
  const thresholds = Array.from(new Set(cost.flat())).sort((a, b) => a - b);
  function includesGap(p, q) {
    const [x, y] = K.diff(p, q),
      d = Math.hypot(x, y);
    if (d <= 2 * noise) return [[-Math.PI, Math.PI]];
    const angle = Math.atan2(x, -y),
      r = Math.asin((2 * noise) / d);
    return [-2, -1, 0, 1, 2].map((k) => [
      angle + k * Math.PI - r,
      angle + k * Math.PI + r,
    ]);
  }
  for (const value of thresholds) {
    for (const site of sites) {
      const blocked = [];
      for (let mask = 1; mask < 1 << n; mask++) {
        const group = range(n, (i) => i).filter((i) => mask & (1 << i));
        if (cost[0].some((_, j) => group.every((i) => cost[i][j] <= value)))
          continue;
        let parts = [[0, Math.PI]];
        for (const i of group)
          for (const j of group)
            if (i < j) {
              const pieces = includesGap(site.points[i], site.points[j]);
              parts = parts.flatMap(([a, b]) =>
                pieces
                  .map(([c, d]) => [Math.max(a, c), Math.min(b, d)])
                  .filter(([l, r]) => l <= r),
              );
            }
        blocked.push(...parts);
      }
      let last = 0;
      for (const [a, b] of blocked.sort((l, r) => l[0] - r[0])) {
        if (a > last + 1e-10) break;
        last = Math.max(last, b);
      }
      if (last < Math.PI - 1e-10) return value;
    }
  }
  throw new Error("No robust action");
}
let seed = 75413;
function rnd() {
  seed = (1664525 * seed + 1013904223) >>> 0;
  return seed / 2 ** 32;
}
for (let test = 0; test < 52; test++) {
  const n = 3 + (test % 4),
    bound = (test % 13) * 0.86;
  const cost = range(n, () => range(5, () => Math.floor(rnd() * 9)));
  const sites = range(4, (j) => ({
    node: j + 1,
    points: range(n, () => [rnd() * 26, rnd() * 25]),
  }));
  const got = C.optimize(sites, cost, bound);
  almost(got.after, direct(sites, cost, bound + 1e-8));
  assert(got.before.mm >= got.after && got.after >= got.oracle);
  const R = sites.map((site) => ({
    node: site.node,
    points: site.points.map(([x, y]) => [10 - y, 2 + x]),
  }));
  almost(got.after, C.optimize(R, cost, bound).after);
  if (!got.selected) continue;
  const { z } = got.selected;
  const index = z
    .flatMap((x) => [
      x - bound,
      x + bound,
      x - (bound + 1e-8),
      x + (bound + 1e-8),
    ])
    .sort((a, b) => a - b);
  for (let j = 0; j < index.length; j++) {
    const x = index[j];
    for (const sample of [x, j === 0 ? x : 0.5 * (x + index[j - 1])]) {
      const result = C.respond(got, cost, sample);
      if (!result.mismatch) {
        assert(result.mm <= got.after + 1e-9);
        for (const k of result.keep)
          assert(cost[k][result.action] <= got.after + 1e-9);
      }
    }
  }
  assert(C.respond(got, cost, 1e4).mismatch);
}
// Contact at a single scalar value counts because the bound is closed.
const row = [
    {
      node: 1,
      points: [
        [0, 0],
        [8, 0],
      ],
    },
  ],
  loss = [
    [0, 10],
    [10, 0],
  ];
assert.equal(C.optimize(row, loss, 4).after, 10);
assert.equal(C.optimize(row, loss, 3.999).after, 0);
// The response rule must never accept a larger group than the design.
const near = C.optimize(
  [
    {
      node: 1,
      points: [
        [0, 0],
        [0, 8.000000015],
      ],
    },
  ],
  loss,
  4,
);
assert.equal(near.after, 10);
assert.equal(near.selected, null);
const separated = C.optimize(
  [
    {
      node: 1,
      points: [
        [0, 0.04899],
        [0, 8.04901],
      ],
    },
  ],
  loss,
  4,
);
assert.equal(separated.after, 0);
const s = separated.selected;
const reading = (0.04899 - s.origin[1]) * s.axis[1] + 4;
assert.deepEqual(C.respond(separated, loss, reading).keep, [0]);
// Every pair agrees on an action but no action works for all three.
const conflicting = [
  [0, 0, 2],
  [2, 0, 0],
  [0, 2, 0],
];
assert.equal(
  C.optimize(
    [
      {
        node: 1,
        points: [
          [0, 0],
          [0, 0],
          [0, 0],
        ],
      },
    ],
    conflicting,
    0,
  ).after,
  2,
);
// Tiny viable sector near a non-axial direction.
const narrow = range(2, (j) => [
  8.000001 * j * Math.cos(0.473),
  8.000001 * j * Math.sin(0.473),
]);
const decision = C.optimize([{ node: 3, points: narrow }], loss, 4);
assert(decision.selected && decision.after === 0);
console.log(
  "52 minimax sets, mirrored orientations, 3-way ambiguity and narrow angle passed",
);
const p = K.compression().program;
const times = [1, 26];
for (const t of times) {
  const start = performance.now();
  const set = C.options(p, t, 0, 90, 1, simulate);
  const pre = performance.now();
  const design = C.design(set, 8, [280, 0], 4);
  if (t === 26) {
    const stuck = C.design(set, 8, [290, 28], 4);
    const regret = C.design(set, 8, [290, 28], 4, "regret");
    almost(stuck.question.before.mm, stuck.question.after);
    almost(stuck.question.oracle, stuck.question.after);
    assert(regret.question.saving > 10);
    assert(C.apply(regret, regret.question.selected.z[1]).avoidable < 1);
    if (process.argv[2]) {
      fs.mkdirSync(process.argv[2], { recursive: true });
      fs.writeFileSync(
        path.join(process.argv[2], "regret.json"),
        JSON.stringify(C.record(regret, regret.question.selected.z[1])),
      );
      fs.writeFileSync(
        path.join(process.argv[2], "stuck.json"),
        JSON.stringify(C.record(stuck)),
      );
    }
  }
  const { question: q } = design;
  console.log(
    "Compression tick",
    t,
    "baseline",
    q.before.mm,
    "bound",
    q.after,
    "ask",
    q.selected?.node,
    "cells",
    q.complete,
    "times",
    pre - start,
    performance.now() - pre,
  );
  if (t === 1) {
    assert.equal(q.before.mm, q.after);
    if (process.argv[2]) {
      fs.mkdirSync(process.argv[2], { recursive: true });
      fs.writeFileSync(
        path.join(process.argv[2], "early.json"),
        JSON.stringify(C.record(design)),
      );
    }
  }
  if (t === 26) assert(q.saving > 5);
  const x = C.apply(design);
  assert.equal(x.program.ends.length, t + 9);
  for (const m of [0, 1, 17, set.entries.length - 1])
    for (const a of [0, 4, 22]) {
      const entry = set.entries[m],
        next = C.continued(set.prefix, set.plans[a], entry);
      const y = solve(next).output;
      const desired = y
        .slice(t)
        .map((p) => p[0])
        .flat(Infinity);
      const actual = set.responses[m].traces[a].flat(Infinity);
      assert(desired.every((v, i) => Math.abs(v - actual[i]) < 1e-10));
    }
  if (!q.selected) continue;
  const test = q.selected.z[0],
    adjusted = C.apply(design, test);
  assert(adjusted.keep.includes(0));
  assert(C.apply(design, 1e4).mismatch);
  const packet = C.record(design, test, "example");
  if (process.argv[2]) {
    const dir = process.argv[2];
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, "reach.json"), JSON.stringify(packet));
    fs.writeFileSync(
      path.join(dir, "boundary.json"),
      JSON.stringify(C.record(design, q.selected.witness.value)),
    );
    fs.writeFileSync(
      path.join(dir, "mismatch.json"),
      JSON.stringify(C.record(design, 1e4)),
    );
    fs.writeFileSync(
      path.join(dir, "unmeasured.json"),
      JSON.stringify(C.record(design)),
    );
    fs.writeFileSync(
      path.join(dir, "chosen.json"),
      JSON.stringify(packet.program),
    );
    fs.writeFileSync(
      path.join(dir, "choice.csv"),
      K.csv(solve(packet.program).output),
    );
  }
}
// A suffix change or a second lead must have no influence on this choice.
const first = RF_TABLE_DATA.program,
  next = structuredClone(first);
for (let t = 24; t < next.ends.length; t++) next.ends[t][1][1][1] += 0.05;
assert.deepEqual(C.isolate(first, 23, 1), C.isolate(next, 23, 1));
const set = C.options(first, 23, 1, 75, 1, simulate);
const q = C.design(set, 8, [610, 515], 5).question;
console.log(
  "Four-lead example worst target miss before/after",
  q.before.mm,
  q.after,
  "selected",
  q.selected?.node,
);
