// Compare the fitted client model to the recorded benchmark and a native CSV.
"use strict";
const fs = require("node:fs"),
  assert = require("node:assert/strict");
require("../web/bench/model.js");
require("../web/bench/demo.js");
const F = global.RF_B;
const original = process.argv[2]
  ? JSON.parse(fs.readFileSync(process.argv[2]))
  : global.RF_BENCH;
const close = (x, y, tol = 1e-9) =>
  assert(
    Number.isFinite(x) && Math.abs(x - y) < tol,
    "Expected " + x + " near " + y,
  );
const study = fs
  .readFileSync("results/tendon/trials.csv", "utf8")
  .trimEnd()
  .split(/\r?\n/)
  .slice(1)
  .map((l) => l.split(","))
  .filter((r) => r[0] === original.label);
let comparisons = 0;
for (const law of ["phase", "choose", "fixed", "bank"]) {
  for (const plan of Object.keys(original.schedules)) {
    const x = F.run(original, { law, plan });
    if (study.length) {
      const row = study.find(
        (r) =>
          r[2] === law + "_joint" &&
          r[1] === (plan === "start" ? "start_tail" : plan),
      );
      close(x.error[0], Number(row[3]), 1e-7);
      close(x.error[1], Number(row[4]), 1e-7);
      comparisons++;
    }
    if (plan !== "uniform") continue;
    const s = x.model;
    for (const [i, c] of [
      [2011, 2],
      [4498, 4],
    ]) {
      const q = F.alternatives(s, i, c, 1);
      const plus = F.predict(s, q.hi),
        minus = F.predict(s, q.lo);
      close(plus[i][c] - x.hat[i][c], q.width);
      close(x.hat[i][c] - minus[i][c], q.width);
      const delta = q.hi.map((z, j) => z - s.theta[j]);
      close(
        F.dot(
          delta,
          s.H.map((row) => F.dot(row, delta)),
        ),
        1,
      );
      const proposal = F.advise(s, i, c);
      assert(
        proposal.tick < original.cutoff && !s.indices.includes(proposal.tick),
      );
      const change = structuredClone(original);
      change.observed[proposal.tick][c] += 0.014;
      const alt = F.run(change, { law, plan });
      assert.deepEqual(alt.hat, x.hat);
      assert.deepEqual(F.advise(alt.model, i, c), proposal);
      const extra = F.run(original, { law, plan, extras: [proposal.tick] });
      const improved = F.alternatives(extra.model, i, c, 1);
      close(improved.width / q.width, proposal.ratio, 1e-8);
      assert.notDeepEqual(
        F.run(change, { law, plan, extras: [proposal.tick] }).hat,
        extra.hat,
      );
      assert.throws(() => F.run(original, { law, plan, extras: [1000] }));
    }
    if (law === "phase") {
      assert.throws(() => F.compile(original.laws, law, s));
      assert.throws(() => F.run(original, { law, plan, gain: 0.9 }));
      continue;
    }
    const model = F.compile(original.laws, law, s);
    const edited = F.run(original, { law, plan, gain: 0.91 });
    assert.equal(edited.error, null);
    assert.deepEqual(edited.angle.slice(0, 1000), x.angle.slice(0, 1000));
    assert.deepEqual(edited.model.theta, x.model.theta);
    assert.notDeepEqual(edited.hat.slice(1000), x.hat.slice(1000));
    const save = F.evaluate(F.features(edited.angle), model.coefficients);
    save.forEach((z, i) => z.forEach((a, c) => close(a, edited.hat[i][c])));
  }
}
if (process.argv[3]) {
  const rows = fs
    .readFileSync(process.argv[3], "utf8")
    .trim()
    .split(/\r?\n/)
    .slice(1);
  const ref = F.run(original, { law: "bank", plan: "uniform" }).hat;
  assert.equal(rows.length, 4000);
  let peak = 0;
  rows.forEach((r, i) => {
    const [tick, u, ...v] = r.split(",").map(Number);
    assert.equal(tick, i + 1000);
    assert.equal(v.length, 6);
    close(u, original.angle[tick]);
    v.forEach((z, k) => {
      close(z, ref[tick][k]);
      peak = Math.max(peak, Math.abs(z - ref[tick][k]));
    });
  });
  console.log("Largest response export gap", peak);
}
console.log(
  original.label,
  "response, alternative fits, one-reading update and intervention passed.",
  comparisons,
  "recorded comparisons",
);
