// The same capped search is implemented independently in Python and in
// the lab. Compare each objective against native C++ and test the bounds.
const assert = require("node:assert/strict"),
  fs = require("node:fs"),
  F = require("../web/kernel.js");
require("../web/experiment.js");
require("../web/reach.js");

function near(a, b, eps = 1e-6) {
  assert(Math.abs(a - b) < eps, String(a) + " vs " + b);
}
async function run(path) {
  const d = F.validate(JSON.parse(fs.readFileSync(path)));
  const meta = d.shape_search;
  const c = F.defaults(d);
  const roll = F.replay(d);
  const stats = F.shapeStats(d, roll.runs);
  const radius = meta.virtual_radius_m;
  const bracket = F.shapeCertificate(d, radius);
  assert(bracket.minimum_error_um <= bracket.witness_error_um);
  const exact = structuredClone(d);
  exact.shape_goal = exact.trial.start[1];
  assert.equal(F.shapeCertificate(exact, 0).minimum_error_um, 0);
  const s = await F.searchShape(d, c, radius);
  assert.equal(s.size, meta.actions);
  near(s.limits.difference * 1000, meta.checks.length_gap_mm);
  for (const [a, b] of [
    [s.best, meta.searched],
    [s.direct, meta.direct],
    [s.hold, meta.hold],
  ]) {
    near(a.worst, b.max_mm);
    a.costs.forEach((v, i) => near(v, b.member_mm[i]));
    for (const k of ["middle", "end"]) {
      a[k].forEach((v, i) => near(v, b[k + "_m"][i], 1e-10));
      assert(F.norm(a[k]) <= radius + 1e-10);
    }
    const u = { ...c, program: "shape", shapeMove: a };
    const w = F.validate(F.experiment(d, u));
    const result = F.shapeStats(d, F.replay(w).runs);
    result.forEach((row, i) => {
      near(row.error, a.costs[i]);
      if (row.peak <= 0.05) {
        assert(row.error + 1e-6 >= s.limits.freeMiss);
        assert(row.error + 1e-6 >= bracket.minimum_error_um / 1000);
      }
    });
  }
  stats.forEach((row, i) => {
    near(row.error, meta.searched.member_mm[i]);
    near(row.clear, meta.checks.members[i].lowest_surface_mm);
    near(row.peak, meta.checks.members[i].peak_stretch_fraction);
  });
  assert(s.best.worst <= Math.min(s.direct.worst, s.hold.worst));
  const held = F.shapePath(d.trial, s.hold);
  assert.deepEqual(held.driver[0], d.trial.driver[0]);
  for (const row of held.driver.slice(2))
    row.forEach(([pin, ...p], i) => {
      if (pin) assert.deepEqual(p, d.trial.start[1][i]);
    });
  const forged = structuredClone(d);
  forged.shape_goal[2][1] += 0.1;
  assert.deepEqual(F.replay(forged).mean, roll.mean);
  assert.notEqual(F.shapeScore(forged, roll.mean), F.shapeScore(d, roll.mean));
  forged.shape_goal[2][1] = NaN;
  assert.throws(() => F.validate(forged));
  assert.throws(() => F.shapeLimits(d, -1));
  assert.throws(() =>
    F.shapePath(d.trial, { middle: [0, 0, 0], end: [3, 0, 0] }),
  );
  await assert.rejects(F.searchShape(d, { ...c, pins: [3] }, radius));
  const q = F.shapeLimits(d, 0);
  assert(q.freeMiss >= s.limits.freeMiss);
  assert(q.tipMiss >= s.limits.tipMiss);
  const alter = await F.searchShape(d, { ...c, bend: 0.25 }, 0);
  assert.equal(alter.size, 1);
  assert(Math.abs(alter.best.worst - s.hold.worst) > 0.01);
  console.log(
    "Native path parity",
    s.size,
    "paths, best",
    s.best.worst,
    "mm, bound",
    s.limits.freeMiss,
    "mm, grip miss",
    s.limits.tipMiss,
    "mm",
  );
}
(async () => {
  await F.init(
    ...["solver", "decision", "probe"].map((v) =>
      fs.readFileSync("web/" + v + ".wasm"),
    ),
  );
  for (const name of ["web/shape.json", ...process.argv.slice(2)])
    await run(name);
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
