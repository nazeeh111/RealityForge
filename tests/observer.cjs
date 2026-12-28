// The observer is fitted and replayed in Python. Check the archived fields
// numerically and exercise each transition to the editable models.
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
require("../web/experiment.js");
require("../web/measure.js");
async function main() {
  await F.init(
    ...["solver", "decision", "probe"].map((n) =>
      fs.readFileSync("web/" + n + ".wasm"),
    ),
  );
  const file = process.argv[2] ?? "web/monitor.json";
  const d = F.validate(JSON.parse(fs.readFileSync(file, "utf8"))),
    m = d.monitor;
  const config = F.defaults(d),
    model = F.replay(d);
  assert.equal(config.member, "saved_open");
  assert.equal(F.archive(d, config), m.open);
  assert.throws(() => F.experiment(d, config), /observer fit/);
  const assisted = { ...config, member: "saved_sensor" };
  assert.equal(F.archive(d, assisted), m.assisted);
  for (const key of ["open", "assisted"]) {
    const score = F.errors(d.trial, m[key], d.observation, m.score_ids);
    assert(Math.abs(score.mean - m[key + "_mm"]) < 1e-7);
    assert.equal(score.trace[0], 0);
    console.log(
      key,
      score.mean,
      "mm over",
      m.score_ids.length,
      "interior positions",
    );
  }
  const edited = { ...assisted, bend: 1.65 };
  assert.equal(F.archive(d, edited), null);
  const changed = F.experiment(d, edited);
  assert(!changed.observation && !changed.monitor);
  assert(F.errors(d.trial, F.replay(changed).mean, model.mean).mean > 0.01);
  assert.equal(F.archive(d, { ...assisted, x: 70 }), null);
  for (const mutate of [
    (x) => x.score_ids.push(x.point),
    (x) => x.fit.gain.pop(),
    (x) => (x.assisted[0][1][0] += 0.01),
    (x) => (x.assisted[4][d.trial.frame[0]][2] += 0.05),
    (x) => (x.open_mm += 1),
    (x) => (x.delay_frames = 0),
    (x) => (x.locations[0].kind = "unknown"),
  ]) {
    const bad = structuredClone(d);
    mutate(bad.monitor);
    assert.throws(() => F.validate(bad));
  }
  const program = F.monitorProgram(d);
  assert.deepEqual(Object.keys(program).sort(), [
    "fit",
    "format",
    "trial",
    "units",
    "up",
  ]);
  assert.deepEqual(Object.keys(program.fit).sort(), [
    "gain",
    "head",
    "slot",
    "weights",
  ]);
  const csv = F.sensorCSV(d);
  assert.equal(csv.trim().split("\n").length, d.trial.driver.length);
  const clone = structuredClone(d);
  for (let t = 2; t < d.observation.length; t++) {
    for (const x of m.locations)
      if (x.point !== m.point) clone.observation[t][x.point][0] += 0.05;
  }
  assert.deepEqual(F.monitorProgram(clone), program);
  assert.equal(F.sensorCSV(clone), csv);
  if (process.argv[3]) {
    const path = require("node:path");
    const dest = path.resolve(process.argv[3]);
    assert(dest.startsWith(path.resolve("work") + path.sep));
    fs.mkdirSync(dest, { recursive: true });
    fs.writeFileSync(path.join(dest, "program.json"), JSON.stringify(program), {
      flag: "wx",
    });
    fs.writeFileSync(path.join(dest, "sensor.csv"), csv, { flag: "wx" });
  }
  console.log("Portable monitor fields, scores, error masks and edits passed");
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
