// Simulator parity, data contracts and offline edit checks. No browser used.
"use strict";
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
require("../web/table/example.js");
require("../web/table/core.js");
const F = globalThis.RF_TABLE,
  dir = process.argv[2],
  output = process.argv[3];
const raw = fs.readFileSync(path.join(__dirname, "../web/planar.wasm"));
assert.equal(raw.toString("base64"), globalThis.RF_PLANAR_WASM);
const run = F.engine(raw);
function close(x, y, tol = 1e-7) {
  const a = x.flat(Infinity),
    b = y.flat(Infinity);
  assert.equal(a.length, b.length);
  let worst = 0;
  for (let i = 0; i < a.length; i++)
    worst = Math.max(worst, Math.abs(a[i] - b[i]));
  assert(worst < tol, "maximum coordinate discrepancy " + worst);
  return worst;
}
const doc = F.session(
  dir
    ? JSON.parse(fs.readFileSync(path.join(dir, "session.json")))
    : globalThis.RF_TABLE_DATA,
);
const p = doc.program,
  x = run(p).output;
assert.throws(() => run({ ...p, observations: x }));
assert.throws(() => run({ ...p, law: { ...p.law, drag: -0.1 } }));
assert.throws(() => F.session({ ...doc, paths: { wrong: x } }));
assert.throws(() => F.session({ ...doc, observations: x.slice(2) }));
close(x.slice(0, 2), p.start, 1e-12);
const moments = F.assess(x, doc.observations);
if (dir) {
  const model = F.session(
    JSON.parse(fs.readFileSync(path.join(dir, "program.planar.json"))),
  ).program;
  close(run(model).output, x);
  const y = F.fromCSV(fs.readFileSync(path.join(dir, "mechanics.csv"), "utf8"));
  console.log(
    "Native vs WASM peak difference mm",
    1000 * close(x, y.observations),
  );
  if (doc.observations) {
    const capture = F.fromCSV(
      fs.readFileSync(path.join(dir, "capture.csv"), "utf8"),
    );
    if (doc.kind === "camera") {
      assert.equal(capture.turn_source, "assumed zero");
      assert.throws(() => F.session({ ...doc, kind: "capture" }));
    } else {
      assert.deepEqual(capture.program.start, p.start);
      assert.deepEqual(capture.program.ends, p.ends);
      assert.deepEqual(capture.program.turns, p.turns);
    }
    assert.deepEqual(capture.observations, doc.observations);
  }
}
const k = Math.max(2, Math.floor(x.length * 0.45));
const action = F.displaced(p, {
  handle: -1,
  dx: 45,
  dy: 12,
  yaw: 18,
  onset: k,
});
const move = run(action).output;
close(move.slice(0, k), x.slice(0, k), 1e-12);
assert(Math.abs(move.at(-1)[2][0][0] - x.at(-1)[2][0][0] - 0.045) < 1e-10);
const altered = F.displaced(p, { bends: [0, 15, 0, -3] });
const y = run(altered).output;
assert(
  Math.abs(y[1][1][7][1] - x[1][1][7][1]) > 0.0001 ||
    Math.abs(y[1][1][7][0] - x[1][1][7][0]) > 0.0001,
);
close(
  y.map((v) => v[0]),
  x.map((v) => v[0]),
  1e-12,
);
for (const law of F.types) {
  const d = F.displaced(p, {
    material: { law, drag: 0.082, hub: 3, plug: 4, memory: 0.5 },
  });
  const r = run(d);
  assert(r.output.flat(Infinity).every(Number.isFinite));
  assert(
    r.output.slice(2).some((v, t) => F.dist(v[1][8], x[t + 2][1][8]) > 0.0001),
  );
}
const bounded = F.csv(x, p.turns)
  .trim()
  .split("\n")
  .filter(
    (s, i) =>
      i === 0 || +s.split(",")[0] < 2 || [0, 15].includes(+s.split(",")[2]),
  )
  .join("\n");
const parsed = F.fromCSV(bounded);
assert.equal(parsed.observations, null);
assert.deepEqual(parsed.program.start, p.start);
assert.throws(() => F.fromCSV(bounded + "\n" + bounded.split("\n").at(-1)));
assert.throws(() => F.fromCSV(bounded.replace("0,0,0,", "0,0,1,")));
assert.throws(() => F.fromCSV(bounded.replace("0,0,0,", "0,,0,")));
assert.throws(() => F.fromCSV(bounded.slice(0, bounded.lastIndexOf("\n"))));
if (doc.hypotheses) {
  const a = doc.hypotheses,
    [c, j] = a.query;
  const v = F.fit(a);
  assert(Math.abs(F.sum(v.weights) - 1) < 1e-12);
  const f = F.fit(a, doc.observations?.[0][c][j] ?? a.shapes[0][c][j]);
  assert(Math.abs(F.sum(f.weights) - 1) < 1e-11);
  const z = F.displaced(p, { shape: f.shape });
  if (doc.paths.selected) close(z.start, doc.paths.selected.slice(0, 2), 1e-10);
  if (doc.paths.joint)
    close(
      F.displaced(p, { shape: a.shapes[0] }).start,
      doc.paths.joint.slice(0, 2),
      1e-10,
    );
}
assert.equal(F.segments([0, 0], [1, 0], [0.5, -2], [0.5, 1])[2], 0);
assert(Math.abs(F.segments([0, 0], [1, 0], [2, 0], [2, 4])[2] - 1000) < 1e-9);
if (output) {
  fs.mkdirSync(output, { recursive: true });
  fs.writeFileSync(
    path.join(output, "trial.planar.json"),
    JSON.stringify(action),
  );
  fs.writeFileSync(path.join(output, "browser.csv"), F.csv(move));
}
console.log(
  doc.kind,
  "frames",
  x.length,
  "mean mm",
  moments.mm,
  "min gap mm",
  moments.pairs[moments.launch].mm,
);
