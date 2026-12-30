// End-to-end pixels, camera geometry, simulation and negative controls.
// No browser or native JS packages required.
"use strict";
const fs = require("node:fs"),
  assert = require("node:assert/strict");
require("../web/table/example.js");
require("../web/table/core.js");
require("../web/table/reader.js");
const K = globalThis.RF_TABLE,
  V = globalThis.RF_VIDEO;
const api = V.instruments(),
  solve = K.engine(Buffer.from(RF_PLANAR_WASM, "base64"));
for (const key of ["eye", "trace", "planar", "contrast"])
  assert.equal(
    fs.readFileSync("web/" + key + ".wasm").toString("base64"),
    globalThis["RF_" + key.toUpperCase() + "_WASM"],
  );
function set(image, w, h, x, y, color) {
  if (x < 0 || x >= w || y < 0 || y >= h) return;
  const p = 4 * (x + y * w);
  for (let i = 0; i < 3; i++) image[p + i] = color[i];
  image[p + 3] = 255;
}
function paint(w, h, points, light = false, occlude = false, extra = false) {
  const x = new Uint8ClampedArray(w * h * 4).fill(light ? 20 : 227);
  const ink = light ? [234, 235, 229] : [27, 29, 31];
  function dot([px, py], radius, color) {
    const a = Math.round(px),
      b = Math.round(py);
    for (let i = -radius; i <= radius; i++)
      for (let j = -radius; j <= radius; j++)
        if (i * i + j * j <= radius * radius) set(x, w, h, a + i, b + j, color);
  }
  for (const p of points) dot(p, 2, ink);
  if (extra)
    for (let j = 0; j <= 500; j++)
      dot(K.lerp(points[0], points.at(-1), j / 500), 2, ink);
  dot(points[0], 8, [231, 22, 34]);
  if (!occlude) dot(points.at(-1), 8, [5, 60, 233]);
  return x;
}
function scene(t = 0, flip = 1, theta = 0, factor = 1, late = 0) {
  const phase = Math.max(0, t - 1) * 0.19;
  return Array.from({ length: 1001 }, (_, j) => {
    const z = j / 1000;
    const u = factor * (-161 + z * (322 - 23 * (1 - Math.cos(phase))) + late);
    const v =
      factor *
      flip *
      (z * 20 * Math.sin(phase) -
        (63 + 6 * Math.sin(phase)) * Math.sin(Math.PI * z));
    return [
      245 + Math.cos(theta) * u - Math.sin(theta) * v,
      225 + Math.sin(theta) * u + Math.cos(theta) * v,
    ];
  });
}
const w = 490,
  h = 450;
const points = scene();
const first = paint(w, h, points),
  ends = [points[0], points.at(-1)];
const redBlue = api.pins(w, h, first);
assert.equal(redBlue.code, 0);
assert(K.dist(redBlue.xy[0], ends[0]) < 1e-10);
assert.equal(api.pins(w, h, paint(w, h, points, false, true)).code, 4);
assert.throws(() => api.pins(w, h, new Uint8Array(10)));
const missing = V.reader(api, w, h),
  onlyRed = paint(w, h, points, false, true);
assert.throws(() => missing.accept(onlyRed, missing.measure(onlyRed)));
missing.accept(onlyRed, missing.measure(onlyRed), { 1: ends[1] });
assert.equal(missing.notes[0][1], "clicked");
let worst = 0;
for (const [flip, theta, factor, light] of [
  [1, 0, 1, false],
  [-1, 1.35, 0.88, false],
  [-1, -0.63, 1.1, true],
  [1, 2.4, 0.6, false],
  [1, Math.PI / 2, 0.88, true],
]) {
  const image = scene(0, flip, theta, factor),
    pixels = paint(w, h, image, light);
  const tape = V.reader(api, w, h);
  tape.accept(pixels, tape.measure(pixels));
  const r = tape.route({ light });
  for (const p of r.main.xy)
    worst = Math.max(worst, Math.min(...image.map((q) => K.dist(p, q))));
  assert.throws(() => tape.route({ point: [w, h] }));
}
assert(worst < 5, "geometric alignment error " + worst);
const fork = V.reader(api, w, h),
  distractor = paint(w, h, points, false, false, true);
fork.accept(distractor, fork.measure(distractor));
const direct = fork.route(),
  guided = fork.route({ point: points[500] });
assert(Math.abs(direct.main.xy[8][1] - guided.main.xy[8][1]) > 50);
function make(late = 0) {
  const tape = V.reader(api, w, h);
  for (let i = 0; i < 24; i++) {
    const pixels = paint(w, h, scene(i, 1, 0, 1, i > 16 ? late : 0));
    tape.accept(pixels, tape.measure(pixels));
  }
  // Later pixels must not be retained or accessible to the visual fit.
  assert.deepEqual([...tape.pictures.keys()], [0, 3, 6, 9, 12]);
  const route = tape.route();
  assert.throws(() => V.build(tape, route, NaN, solve));
  return V.build(tape, route, 322, solve);
}
const doc = make(),
  shifted = make(13);
assert.deepEqual(doc.identification, shifted.identification);
assert.deepEqual(
  doc.paths.fitted.slice(0, 17),
  shifted.paths.fitted.slice(0, 17),
);
assert.notDeepEqual(doc.paths.fitted.at(-1), shifted.paths.fitted.at(-1));
const p = doc.program,
  start = solve(p).output;
assert.deepEqual(start.slice(0, 13), doc.paths.fitted.slice(0, 13));
assert.equal(doc.observations, null);
assert.equal(K.fromCSV(K.csv(start)).program.ends.length, 24);
assert.equal(K.session(JSON.parse(JSON.stringify(doc))).kind, "clip");
const prior = structuredClone(doc);
delete prior.capture.widthPx;
delete prior.capture.heightPx;
assert.equal(K.session(prior).kind, "clip");
for (const change of [
  (s) => (s.plane = s.fixture = Array.from({ length: 6 }, () => [0, 0])),
  (s) => (s.capture.ppm = 1e-18),
  (s) => (s.fixture[3][0] = 0.1),
  (s) => (s.capture.difference_mm = -1),
  (s) => (s.paths.fitted[2][0][5][1] += 4.2),
  (s) => (s.paths.fitted[14][0][9][1] += 0.01),
  (s) => (s.identification.ranked[0].loss = 14),
  (s) => (s.identification.ranked[0].law.hub = 17),
]) {
  const broken = JSON.parse(JSON.stringify(doc));
  change(broken);
  assert.throws(() => K.session(broken));
}
assert.throws(() => K.session({ ...doc, identification: null }));
assert.throws(() => K.session({ ...doc, observations: start }));
assert.deepEqual(K.session(p).program, p);
assert(Number.isFinite(K.assess(start, null).pairs[6].mm));
assert.throws(() => K.displaced(p, { handle: 1 }));
assert.notDeepEqual(start, solve(K.displaced(p, { dy: 12, dx: 5 })).output);
assert.notDeepEqual(start, solve(K.displaced(p, { bow: 22 })).output);
if (process.argv[2]) {
  const path = require("node:path");
  fs.mkdirSync(process.argv[2], { recursive: true });
  for (const [name, value] of [
    ["session.json", doc],
    ["program.planar.json", p],
  ])
    fs.writeFileSync(path.join(process.argv[2], name), JSON.stringify(value));
  fs.writeFileSync(path.join(process.argv[2], "wasm.csv"), K.csv(start));
}
console.log(
  "Five camera poses, max distance to curve",
  worst.toFixed(2),
  "pixels · branch correction, masked endpoint, calibration cutoff and export passed",
);
// Thin wire under a smooth brightness ramp. Opposite flanks should
// disagree with the center at the same locations under polarity reversal.
const ramp = new Uint8Array(w * h);
for (let y = 0; y < h; y++)
  for (let x = 0; x < w; x++) ramp[y * w + x] = 179 + Math.round((53 * x) / w);
const faint = scene().map(([x, y]) => [Math.round(x), Math.round(y)]);
for (const [x, y] of faint)
  for (let dy = -1; dy <= 1; dy++)
    ramp[(y + dy) * w + x] = 123 + Math.round((53 * x) / w);
const clean = ramp.slice();
const raised = api.ridges(w, h, ramp);
assert.deepEqual(ramp, clean);
assert.deepEqual(
  raised,
  api.ridges(
    w,
    h,
    Uint8Array.from(ramp, (x) => 255 - x),
    true,
  ),
);
assert.equal(raised[0], 230);
for (const [x, y] of faint.slice(4, -4)) assert(raised[y * w + x] < 80);
assert.throws(() => api.ridges(w, h, ramp.subarray(4)));
const error = (route) =>
  Math.max(...route.xy.map((q) => Math.min(...faint.map((p) => K.dist(q, p)))));
const plainTrace = error(api.curve(w, h, ramp, ends)),
  enhancedTrace = error(api.curve(w, h, raised, ends));
console.log(
  "Maximum trace distance under ramp",
  plainTrace.toFixed(2),
  "→",
  enhancedTrace.toFixed(2),
  "px",
);
assert(enhancedTrace < 5 && enhancedTrace < plainTrace);
