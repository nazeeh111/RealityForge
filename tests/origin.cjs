// Metrology and camera invariance. No source footage is needed.
"use strict";
const fs = require("node:fs"),
  assert = require("node:assert/strict");
for (const key of ["example", "core", "stability", "project"])
  require("../web/table/" + key + ".js");
const K = RF_TABLE,
  P = K.projects;
function fixture() {
  const doc = structuredClone(RF_TABLE_DATA);
  const plane = [
    [0.1, 0.95],
    [0.73, 0.01],
    [0.01, -0.54],
    [0.08, 0.04],
    [0.01, -0.08],
    [0.05, 0.02],
  ];
  doc.kind = "camera";
  doc.paths = {
    joint: structuredClone(doc.observations),
    recovery: structuredClone(doc.observations),
  };
  doc.trace = {
    recovery: doc.observations.map(([lead], t) =>
      t > 1
        ? { cable: 0, node: 8, center: lead[8], normal: [1, 0], mm: 4 }
        : null,
    ),
  };

  doc.warning = doc.program.ends.map(() => Array(5).fill(false));
  doc.plane = plane;
  doc.fixture = plane.map(([a, b]) => [a * 0.97, b * 1.03]);
  const delta = [0.01, -0.022];
  doc.observations = doc.observations.map((t) =>
    t.map((row) => row.map((p) => K.plus(p, delta))),
  );
  return doc;
}
function project(H, [x, y]) {
  return [0, 1].map((k) =>
    [1, x, y, x * y, x * x, y * y].reduce((s, v, i) => s + v * H[i][k], 0),
  );
}
const doc = K.session(
  process.argv[2]
    ? JSON.parse(fs.readFileSync(process.argv[2], "utf8"))
    : fixture(),
);
const source = JSON.stringify(doc);
const shifted = P.align(doc, null, "tracker");
const a = shifted.doc;
assert.equal(JSON.stringify(doc), source);
assert.deepEqual(doc.observations, a.observations);
assert(K.dist(a.program.ends[0][0][0], doc.observations[0][0][0]) < 1e-12);
for (const [i, t] of doc.paths.joint.entries()) {
  for (const [j, lead] of t.entries()) {
    for (const [k, q] of lead.entries()) {
      const p = a.paths.joint[i][j][k];
      assert(K.dist(K.diff(p, q), shifted.delta) < 1e-10);
      for (const h of ["plane", "fixture"])
        assert(K.dist(project(a[h], p), project(doc[h], q)) < 1e-10);
    }
  }
  if (doc.trace.recovery[i]) {
    const start = doc.trace.recovery[i],
      end = a.trace.recovery[i];
    assert.deepEqual(start.normal, end.normal);
    assert.deepEqual(start.mm, end.mm);
    assert(
      K.dist(project(a.plane, end.center), project(doc.plane, start.center)) <
        1e-10,
    );
  }
}
const [before, after] = P.plugErrors(a);
if (!process.argv[2]) assert(before > 20 && after < 1e-7);
const undo = P.align(a, null, "undo").doc;
assert(!undo.alignment);
assert(K.dist(doc.program.start[1][0][8], undo.program.start[1][0][8]) < 1e-12);
assert(Math.abs(P.plugErrors(undo)[1] - before) < 1e-8);
const bad = structuredClone(a);
bad.alignment.point[1] += 0.08;
assert.throws(() => K.session(bad));
assert.throws(() => P.align(doc, [0, NaN], "manual"));
assert.throws(() => P.align({ ...doc, observations: null }, null, "tracker"));
console.log(
  "XY shift, rays, all camera reprojections and undo verified. Other plugs:",
  before,
  after,
);
