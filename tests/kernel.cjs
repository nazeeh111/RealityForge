const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
require("../web/reach.js");
require("../web/scan.js");
require("../web/measure.js");
(async () => {
  await F.init(
    fs.readFileSync("web/solver.wasm"),
    fs.readFileSync("web/decision.wasm"),
  );
  const w = [0.4, 0.6],
    c = [
      [1, 10],
      [13, 3],
    ];
  const result = F.blood(w, c);
  assert.equal(result.index, 0);
  assert(Math.abs(result.regret - 4.2) < 1e-9);
  assert(Math.abs(F.blood(w, c, [0.9, 0.1]) - 3.3) < 1e-9);
  const doc = F.validate(
    JSON.parse(fs.readFileSync(process.argv[2] || "web/example.json")),
  );
  const y = F.replay(doc);
  const p = y.hybrid || y.mean;
  const ref = doc.hybrid || doc.observation;
  if (ref) {
    const err = F.errors(doc.trial, p, ref);
    console.log("Frames", p.length, "mean difference (mm)", err.mean);
    if (doc.hybrid) assert(err.mean < 1e-5);
  }
  if (doc.metrics) {
    const plan = F.schedule(doc.trial, p);
    const grades = F.grade(plan, doc.observation);
    assert.equal(plan.index, doc.metrics.trigger_frame);
    assert.equal(plan.online, doc.metrics.online_frame);
    for (const key of ["trigger_mm", "online_mm", "oracle_mm", "selected_mm"])
      assert(Math.abs(grades[key] - doc.metrics[key]) < 1e-7, key);
    assert.equal(Number(plan.clearance_mm < 0), doc.metrics.alarm);
    assert.equal(Number(grades.clearance_mm < 0), doc.metrics.breach);
    assert(
      Math.abs(
        Math.abs(grades.clearance_mm - plan.clearance_mm) -
          doc.metrics.clearance_mm,
      ) < 1e-7,
    );
    console.log(
      "Camera frame",
      plan.index,
      "extra distance (mm)",
      grades.trigger_mm,
    );
  }
  const clone = structuredClone(doc);
  for (let f = 2; f < p.length; f++)
    if (clone.observation)
      clone.observation[f].forEach((a, i) => {
        if (!doc.trial.driver[f][i][0]) a.fill(12);
      });
  const after = F.replay(clone);
  assert.deepEqual(p, after.hybrid || after.mean);
  const m = clone.world.members[0].model;
  m.settings[3] = 0;
  assert.notDeepEqual(F.simulate(m, doc.trial).xyz, y.runs[0].xyz);
  console.log("Kernel checks passed");
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
