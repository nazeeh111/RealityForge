"use strict";
const assert = require("node:assert/strict");
require("../web/table/example.js");
for (const key of ["core", "reader", "plane", "stability", "project"])
  require("../web/table/" + key + ".js");
const K = RF_TABLE,
  doc = K.session(RF_TABLE_DATA),
  p = doc.program;
const opt = {
  cable: 1,
  handle: 2,
  point: 8,
  tick: 28,
  dx: -4,
  dy: 19,
  yaw: -8,
  bends: [3, -11, 0, 24],
  onset: 12,
  material: { memory: 0.5, drag: 0.018, law: "slide" },
};
const shape = K.fit(doc.hypotheses).shape;
const program = K.displaced(p, { ...opt, shape });
const save = {
  format: K.projects.format,
  source: doc,
  frames: [],
  settings: {
    ...opt,
    program,
    method: "live",
    geometry: "average",
    sides: [0, 0, 0, 0],
    reference: true,
    photo: false,
    other: true,
  },
};
delete save.settings.material;
const clone = (x) => JSON.parse(JSON.stringify(x));
const replay = K.projects.read(clone(save)),
  solve = K.engine(Buffer.from(RF_BUCKLE_WASM, "base64"));
assert.deepEqual(solve(replay.settings.program).output, solve(program).output);
for (const edit of [
  (x) => (x.settings.tick = -1),
  (x) => (x.settings.bends[1] = 13),
  (x) => (x.frames = ["https://example.org"]),
  (x) => (x.settings.program.ends[45][2][1][0] = 0),
  (x) => (x.settings.sides = [0, 0, 1, 0]),
  (x) => (x.settings.program.law.iterations = 1000),
]) {
  const corrupt = clone(save);
  edit(corrupt);
  assert.throws(() => K.projects.read(corrupt));
}
console.log(
  "Private full-project replay survived round trip. Conflicting controls, URLs and malformed edits rejected.",
);
