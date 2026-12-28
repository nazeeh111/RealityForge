// Offline parser and frozen endpoint estimator imported from public studies.
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
require("../web/experiment.js");
require("../web/measure.js");
function csv(x, dt, scale) {
  const head = [
    "time_s",
    ...x[0].flatMap((_, i) => ["x", "y", "z"].map((k) => i + "." + k)),
  ].join(",");
  return (
    [
      head,
      ...x.map((p, i) => [dt * i, ...p.flat().map((v) => scale * v)].join(",")),
    ].join("\r\n") + "\r\n"
  );
}
function checkStudy(file) {
  const doc = F.validate(JSON.parse(fs.readFileSync(file, "utf8")));
  const t = doc.trial,
    n = t.start[0].length;
  const text = csv(doc.observation, t.dt, 1000);
  const input = F.metricCSV(text),
    chains = t.chains.map((p) => p.join(",")).join("\n");
  const grips = t.driver[0].flatMap((a, i) => (a[0] ? [i] : [])).join(",");
  const capture = F.toCapture(input, "example", chains, grips, 0.001);
  const world = F.fromCapture(capture);
  const predict = F.replay(world);
  assert.equal(world.trial.start[0].length, n);
  assert.throws(() => F.metricCSV(text.replace("0.y", "1.x")), /order/);
  assert.throws(() => F.metricCSV(text.replace("0.z", "0.q")), /order/);
  assert.throws(
    () => F.metricCSV(text.replace(/\r\n[^,]+,/, "\r\n,")),
    /number/,
  );
  const lines = text.trim().split("\r\n");
  lines.splice(3, 1);
  assert.throws(() => F.metricCSV(lines.join("\n")), /clock/);
  assert.throws(() => F.toCapture(input, "name", "1, ,3", grips, 0.001), /IDs/);
  if (doc.world.drift) {
    assert.equal(world.world.drift, doc.world.drift);
    const err = F.errors(world.trial, predict.hybrid, doc.hybrid);
    console.log(
      "Two-pose rebuild",
      n,
      "points, average discrepancy from sealed model mm",
      err.mean,
    );
    assert(err.mean < 1e-5);
    assert.deepEqual(
      world.world.members.map((m) => m.tangent),
      [false, false, true, true],
    );
    const edited = F.experiment(world, {
      ...F.defaults(world),
      release: true,
      start: 0,
      duration: 0.5,
      z: 70,
    });
    assert(!edited.world.drift);
    const path = F.guided(edited.trial, edited.world.members[2]);
    assert.equal(path.driver[1][1][0], 1);
    assert.equal(path.driver.at(-1)[1][0], 0);
    assert.equal(path.driver.at(-1).at(-2)[0], 1);
    const after = F.replay(F.validate(edited));
    assert(F.errors(t, after.mean, predict.hybrid).mean > 0.1);
    const spoof = structuredClone(capture);
    for (let i = 2; i < spoof.xyz.length; i++) spoof.xyz[i][2].fill(9);
    assert.deepEqual(F.replay(F.fromCapture(spoof)).hybrid, predict.hybrid);
  }
}
async function main() {
  await F.init(
    ...["solver", "decision", "probe"].map((n) =>
      fs.readFileSync("web/" + n + ".wasm"),
    ),
  );
  const files = process.argv.slice(2);
  checkStudy("web/example.json");
  checkStudy("web/fixture.json");
  for (const f of files) checkStudy(f);
  console.log("CSV import and study checks passed");
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
