"use strict";
const assert = require("node:assert/strict");
require("../web/table/example.js");
require("../web/table/core.js");
require("../web/table/reader.js");
require("../web/table/plane.js");
require("../web/table/lens.js");
const V = RF_VIDEO,
  K = RF_TABLE,
  R = K.measurement,
  w = 630,
  h = 440;
const camera = ([x, y]) => [
  (700 * x + 48 * y + 39) / (1 + 0.17 * x + 0.27 * y),
  (397 - 610 * y + 42 * x) / (1 + 0.17 * x + 0.27 * y),
];
const corners = [
  [0, 0.5],
  [0.75, 0.5],
  [0.75, 0],
  [0, 0],
].map(camera);
const map = V.survey(corners, w, h, 750, 500);
for (const [i, p] of [
  [0, 0.5],
  [0.75, 0.5],
  [0.75, 0],
  [0, 0],
].entries()) {
  const [u, v] = V.project(map.plane, p);
  assert(K.dist([u * w - 0.5, v * h - 0.5], corners[i]) < 1e-9);
}
for (let i = 0; i <= 7; i++)
  for (let j = 0; j <= 10; j++) {
    const u = 0.1 * i,
      v = 0.05 * j;
    const source = camera([u, v]),
      target = [u * map.ppm, (0.5 - v) * map.ppm];
    assert(K.dist(source, V.project(map.raw, target)) < 1e-9);
    assert(K.dist(target, V.project(map.toBoard, source)) < 1e-9);
  }
assert.throws(() =>
  V.survey([corners[1], corners[0], ...corners.slice(2)], w, h, 750, 500),
);
assert.throws(() => V.survey(corners, w, h, -750, 500));
assert.throws(() =>
  V.survey(
    [
      [0, 0],
      [12, 0],
      [10, 6],
      [0, 10],
    ],
    w,
    h,
    750,
    500,
  ),
);
const api = V.instruments(),
  raw = V.reader(api, w, h);
function point(s, t) {
  return [0.1 + s * 0.55, 0.2 + 0.098 * Math.sin(Math.PI * s) + s * 0.003 * t];
}
function frame(t) {
  const pixels = new Uint8Array(w * h * 4).fill(230);
  const dot = ([u, v], r, color) => {
    for (let a = -r; a <= r; a++)
      for (let b = -r; b <= r; b++)
        if (a * a + b * b <= r * r)
          pixels.set(color, 4 * (Math.round(u) + a + w * (Math.round(v) + b)));
  };
  for (let i = 0; i <= 620; i++)
    dot(camera(point(i / 620, t)), 2, [18, 20, 24, 255]);
  dot(camera(point(0, t)), 7, [228, 29, 0, 255]);
  dot(camera(point(1, t)), 7, [5, 30, 248, 255]);
  return pixels;
}
for (let t = 0; t < 19; t++) {
  const pixels = frame(t);
  raw.accept(pixels, raw.measure(pixels));
}
const tape = V.rectify(api, raw, corners, 750, 500);
assert.deepEqual([...tape.pictures.keys()], [0, 3, 6, 9, 12]);
assert(Math.abs(tape.separation - 550) < 2.5);
assert.notDeepEqual(raw.ends, tape.ends);
const trace = tape.route();
const doc = V.build(
  tape,
  trace,
  tape.separation,
  K.engine(Buffer.from(RF_PLANAR_WASM, "base64")),
);
assert.deepEqual(doc.capture.survey.corners, corners);
const restored = K.session(JSON.parse(JSON.stringify(doc)));
const hand = structuredClone(restored);
hand.plane[0][0] += 0.01;
assert.throws(() => K.session(hand));
const errors = doc.program.start[0][0].map((x) =>
  Math.min(
    ...Array.from({ length: 1101 }, (_, j) => K.dist(x, point(j / 1100, 0))),
  ),
);
const max = 1000 * Math.max(...errors);
assert(max < 9, "incorrect physical scale " + max);
const P = doc.plane,
  inv = V.inv(P);
const screen = {
  screen: (x) => {
    const [a, b] = V.project(P, x);
    return [a * w, b * h];
  },
  metric: ([a, b]) => V.project(inv, [a / w, b / h]),
};
for (const i of [0, 1]) {
  const expected = K.plus(raw.ends[4][i], [0.5, 0.5]);
  assert(K.dist(screen.screen(doc.program.ends[4][0][i]), expected) < 1e-8);
}
const q = { center: [0.4, 0.2], normal: [0.6, 0.8] };
for (const offset of [-45, 26.5, 65])
  assert(
    Math.abs(R.project(screen, q, R.mark(screen, q, offset)) - offset) < 1e-8,
  );
console.log(
  "Tilt correction and projection round trip, maximum discrepancy",
  max.toFixed(2),
  "mm at 16 positions on a 550 mm chord.",
);
