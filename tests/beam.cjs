// WebAssembly, Python interoperability, edits, unknown roll, and no look-ahead.
"use strict";
const fs = require("node:fs"),
  assert = require("node:assert/strict"),
  path = require("node:path");
const F = require("../web/kernel.js");
require("../web/beam.js");
require("../web/experiment.js");
require("../web/measure.js");
require("../web/roll.js");
const read = (p) => JSON.parse(fs.readFileSync(p, "utf8"));
const compare = (x, y, limit = 1e-10) => {
  const a = x.flat(2),
    b = y.flat(2);
  assert.equal(a.length, b.length);
  let gap = 0;
  for (let k = 0; k < a.length; k++) gap = Math.max(gap, Math.abs(a[k] - b[k]));
  assert(gap < limit, String(gap));
  return gap;
};
async function run() {
  const html = fs.readFileSync("RealityForge.html", "utf8");
  const store = JSON.parse(html.match(/window\.RF_FILES=({[^;]+});/)[1]);
  const bytes = Buffer.from(store["beam.wasm"], "base64");
  assert.deepEqual(bytes, fs.readFileSync("web/beam.wasm"));
  await F.initBeam(bytes);
  const demo = F.validate(read("web/beam.json"));
  const t = demo.trial,
    p = F.defaults(demo);
  const base = F.replay(demo),
    x = base.mean;
  assert.equal(base.runs.length, 3);
  const rerun = (opts) => {
    const prog = F.experiment(demo, { ...p, ...opts });
    assert(!("observation" in prog));
    assert(!JSON.stringify(prog).includes('"xyz"'));
    return F.replay(F.validate(prog)).mean;
  };
  compare(x, rerun({}));
  for (const edit of [
    { x: 50 },
    { length: 1.05 },
    { span: 4, section: 0.9 },
    { socket: 0 },
    { stretch: 1 },
    { member: "left" },
    { iterations: 0 },
    { rollLeft: 23 },
    { choice: 2 },
    { measurement: 240 },
  ]) {
    const result = rerun(edit);
    assert(F.errors(t, x, result).mean > 0.001, JSON.stringify(edit));
  }
  assert.throws(() => rerun({ release: true }));
  assert.throws(() => rerun({ pins: [6] }));
  assert.throws(() => rerun({ span: 1 }));
  assert.throws(() => rerun({ choice: 12 }));
  assert.throws(() => rerun({ rollRight: 181 }));
  const origin = structuredClone(demo);
  for (const pose of origin.observation.slice(2)) pose[6][2] += 0.13;
  compare(F.replay(origin).mean, x);
  const model = F.experiment(demo, p);
  const prefix = structuredClone(model);
  prefix.trial.driver = prefix.trial.driver.slice(0, 33);
  compare(x.slice(0, 33), F.replay(prefix).mean);
  for (const [j, angle] of [
    [1, -20],
    [2, 20],
  ])
    compare(base.runs[j].xyz, rerun({ rollLeft: angle, rollRight: angle }));
  const bad = structuredClone(demo);
  bad.completion.points[11][0][0] += 0.05;
  assert.throws(() => F.validate(bad));
  const arcs = F.rollArcs(t, x[70], 20);
  for (const [k, z] of arcs.entries()) {
    const tip = t.chains[k + 1].at(-1);
    compare(
      [z[0], z[12], z[24]],
      [base.runs[1].xyz[70][tip], x[70][tip], base.runs[2].xyz[70][tip]],
    );
  }
  const target = F.referenceMarker(t);
  const actions = F.beamActions(demo, p, target);
  assert(actions.ranked.length > 0 && actions.count === 21);
  for (const proposal of actions.ranked) {
    const alt = F.replay(F.experiment(demo, proposal.settings));
    const gap = (z) => 1000 * F.norm(F.sub(z.at(-1)[target], actions.target));
    assert(Math.abs(proposal.nominal - gap(alt.mean)) < 1e-8);
    for (const run of alt.runs) assert(gap(run.xyz) <= proposal.worst + 1e-8);
  }
  const plan = F.rollCamera(model, x, target);
  assert(plan.policy.optimized);
  const fixture = F.rollDesign(
    [
      { c: 125, a: 0, b: 120 },
      { c: 100, a: 0, b: -20 },
    ],
    50,
    50,
    0.5,
    2,
  );
  assert(
    Math.abs(fixture.optimized.bound_mm2 - (2 * 140) / 50) <=
      fixture.precision_mm2 + 1e-10,
  );
  const no = F.rollDesign(
    [
      { c: 2, a: 1, b: 1 },
      { c: 2, a: 1, b: -1 },
    ],
    50,
    0,
    0.5,
    2,
  );
  assert(no.sign === null && no.optimized === null);
  console.log(
    "Embedded equilibrium solver, action bounds and optional probe passed.",
  );
  for (const dir of process.argv.slice(2)) {
    const get = (key) => path.join(dir, key);
    for (const key of ["paired", "loaded"]) {
      if (!fs.existsSync(get(key + ".json"))) continue;
      const doc = F.validate(read(get(key + ".json")));
      const y = F.replay(doc).mean;
      const csv = F.metricCSV(fs.readFileSync(get(key + ".csv"), "utf8"));
      const gap = compare(y, csv.xyz);
      if (key === "paired" && fs.existsSync(get("update.json"))) {
        const updated = read(get("update.json"));
        const est = F.experiment(doc, {
          ...F.defaults(doc),
          measurement: updated.reading.mm,
        });
        compare(F.replay(updated).mean, F.replay(est).mean);
      }
      if (fs.existsSync(get(key + ".session.json"))) {
        const session = F.validate(read(get(key + ".session.json")));
        compare(F.replay(session).mean, y);
      }
      if (key === "loaded") {
        const reference = read(get("camera.json"));
        const camera = F.rollCamera(doc, y, F.referenceMarker(doc.trial));
        for (const m of ["nominal", "guard", "sign", "optimized"]) {
          const a = reference.policy[m],
            b = camera.policy[m];
          assert.equal(!!a, !!b);
          if (!a) continue;
          if (a.index != null) assert.equal(a.index, b.index);
          else {
            assert.equal(a.low.index, b.low.index);
            assert.equal(a.high.index, b.high.index);
            assert(Math.abs(a.threshold_mm - b.threshold_mm) < 0.001);
          }
          assert(Math.abs(a.bound_mm2 - b.bound_mm2) < 0.001);
        }
      }
      console.log(key, "max cross-runtime gap (m)", gap);
    }
  }
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
