"use strict";
const assert = require("node:assert/strict"),
  fs = require("node:fs");
require("../web/table/example.js");
require("../web/table/core.js");
require("../web/table/reader.js");
require("../web/table/feature.js");
const K = RF_TABLE,
  V = RF_VIDEO;
assert.equal(
  fs.readFileSync("web/patch.wasm").toString("base64"),
  RF_PATCH_WASM,
);
const w = 568,
  h = 322;
const tape = V.reader(V.instruments(), w, h, "features");
function scene(t) {
  const image = new Uint8Array(w * h * 4).fill(220);
  const a = [75 + 2 * t, 122 + t],
    b = [486 - t, 195 - 2 * t];
  const points = [a, b];
  const ink = (x, y, g) => {
    const k = (x + y * w) * 4;
    for (let z = 0; z < 3; z++) image[k + z] = g;
    image[k + 3] = 255;
  };
  for (let i = a[0]; i < b[0]; i++) {
    const u = (i - a[0]) / (b[0] - a[0]);
    const y = Math.round(
      a[1] * (1 - u) + u * b[1] - 60 * Math.sin(Math.PI * u),
    );
    for (let k = -2; k <= 2; k++) ink(i, y + k, 32);
  }
  points.forEach(([x, y], j) => {
    for (let i = -11; i <= 11; i++)
      for (let k = -11; k <= 11; k++)
        if (i * i + k * k <= 121)
          ink(x + i, y + k, i > 0 && k < 0 ? 121 : 23 + j * 18);
  });
  return { points, image };
}
let high = 0;
for (let i = 0; i < 21; i++) {
  const { points, image } = scene(i),
    result = tape.measure(image);
  if (!i) {
    assert.equal(result.code, 6);
    assert.throws(() => tape.accept(image, result));
    tape.accept(image, result, points);
  } else {
    assert.equal(result.code, 0);
    tape.accept(image, result);
    const row = tape.ends.at(-1);
    high = Math.max(high, K.dist(row[0], points[0]), K.dist(row[1], points[1]));
  }
}
assert(high < 1.1, "excessive drift " + high);
assert.equal(tape.measure(new Uint8Array(w * h * 4).fill(190)).code, 6);
const doc = V.build(
  tape,
  tape.route(),
  399,
  K.engine(Buffer.from(RF_PLANAR_WASM, "base64")),
);
assert.equal(doc.capture.mode, "features");
assert.deepEqual(doc.capture.notes[0], ["initial point", "initial point"]);
assert.equal(doc.program.ends.length, 21);
console.log(
  "21 monochrome frames, maximum drift",
  high,
  "pixels. Occlusion stopped both tracks.",
);
