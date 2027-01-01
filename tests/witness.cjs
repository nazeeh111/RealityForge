// Exercise the portable separation proof and its independent native reader.
"use strict";
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
for (const id of [
  "measure",
  "reach",
  "experiment",
  "beam",
  "roll",
  "scan",
  "witness",
])
  require("../web/" + id + ".js");
async function main() {
  const bytes = (id) => fs.readFileSync("web/" + id + ".wasm");
  await F.init(bytes("solver"), bytes("decision"), bytes("probe"));
  await F.initWitness(bytes("witness"));
  const raw = fs.readFileSync(process.argv[2] || "web/example.json", "utf8"),
    session = F.validate(JSON.parse(raw));
  const original = structuredClone(session);
  const q = F.witnessCase(session),
    report = F.witness(q.data, 5000);
  assert.deepEqual(original, session);
  const t = session.trial,
    grip = t.driver[2].findIndex((x) => x[0]);
  if (grip >= 0) {
    const bad = structuredClone(session);
    bad.observation[2][grip][0] += 0.04;
    assert.throws(() => F.witnessCase(bad), /grips/);
  }
  const j = t.observed[0].findIndex((v, i) => v && !t.driver[0][i][0]);
  if (j >= 0) {
    const wrong = structuredClone(session);
    wrong.observation[0][j][0] -= 0.04;
    assert.throws(() => F.witnessCase(wrong), /start/);
  }
  assert.throws(() => F.witness(q.data, -1));
  assert(report.full.lower_um <= report.full.upper_um);
  assert.deepEqual(F.witness(q.data, 5000), report);
  assert.equal(
    report.full.weights.reduce((a, b) => a + b, 0),
    1000000,
  );
  assert.equal(report.samples, q.data.ticks.length);
  if (report.full.upper_um > 0) {
    const loose = F.witness(q.data, report.full.upper_um);
    assert.deepEqual(loose.without, []);
    assert.equal(loose.burst_frames, 0);
  }
  const output = JSON.stringify({
    format: "realityforge.witness/1",
    session,
    report,
  });
  if (process.argv[3] === "-") process.stdout.write(output);
  else {
    if (process.argv[3])
      fs.writeFileSync(process.argv[3], output, { flag: "wx" });
    console.log(
      report.samples,
      report.models,
      report.full.lower_um,
      report.full.upper_um,
      report.burst_frames,
    );
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
