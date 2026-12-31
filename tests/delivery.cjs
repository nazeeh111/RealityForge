// Delivery replay parity and chronology. Optional arguments are private.
const assert = require("node:assert/strict"),
  fs = require("node:fs");
const F = require("../web/kernel.js");
require("../web/scan.js");
require("../web/experiment.js");
async function main() {
  await F.init(
    ...["solver", "decision", "probe"].map((k) =>
      fs.readFileSync("web/" + k + ".wasm"),
    ),
  );
  const input = F.validate(
    JSON.parse(fs.readFileSync(process.argv[2] || "web/scan.json")),
  );
  const open = F.replay(input).hybrid;
  const program = F.scanProgram(input);
  const report = (d) => F.arrivalEstimate(d, open);
  const example = F.validate(F.outage(input));
  const trace = report(example);
  const log = F.arrivalCSV(example);
  const restored = F.validate({
    ...program,
    arrivals: F.arrivalLog(program, log),
  });
  assert.deepEqual(report(restored), trace);
  assert.equal(F.defaults(restored).member, "scan");
  assert.deepEqual(F.scanProgram(restored), program);
  assert(!program.stream && !program.arrivals && !program.observation);
  assert(!restored.observation);
  assert.throws(() => F.scanPackets(example));
  assert.throws(() => F.arrivalLog(input, log));
  assert.throws(() =>
    F.validate({ ...restored, stream: F.scanPackets(input) }),
  );
  const invalid = structuredClone(example);
  invalid.arrivals[0][4] += 0.01;
  assert.throws(() => F.validate(invalid));
  const packetLoss = trace.lost;
  assert(packetLoss > 50 && trace.delayed > 0 && trace.longest >= 1);
  const sufficient = F.scanPackets(input);
  const strict = F.scanEstimate(
    input.trial,
    input.scan,
    input.world.rest,
    open,
    sufficient,
  );
  const all = sufficient.map((v, i) => [
    i + 3,
    i + 2,
    program.scan.sites[i % program.scan.sites.length],
    ...v,
  ]);
  const complete = report({ ...program, arrivals: all });
  assert.deepEqual(complete.estimate.slice(3), strict.slice(3));
  assert.deepEqual(complete.estimate.slice(0, 3), open.slice(0, 3));
  assert.deepEqual(report({ ...program, arrivals: [] }).estimate, open);
  const changed = structuredClone(restored);
  for (const row of changed.arrivals) if (row[0] >= 60) row[4] += 0.01;
  const late = report(changed).estimate;
  assert.deepEqual(late.slice(0, 60), trace.estimate.slice(0, 60));
  assert.notDeepEqual(late.slice(60), trace.estimate.slice(60));
  const onlyFuture = structuredClone(program);
  for (const row of onlyFuture.trial.driver.slice(76))
    for (const v of row) if (v[0]) v[1] += 0.001;
  const q = F.arrivalEstimate(
    { ...onlyFuture, arrivals: restored.arrivals },
    F.replay(onlyFuture).hybrid,
  );
  assert.deepEqual(q.estimate.slice(0, 76), trace.estimate.slice(0, 76));
  for (const row of [
    all[0].map((v, j) => (j === 0 ? 2 : v)),
    all[0].map((v, j) => (j === 2 ? 90 : v)),
    all[0].map((v, j) => (j === 5 ? NaN : v)),
  ]) {
    assert.throws(() =>
      F.arrivalLog(program, F.arrivalHeader + "\n" + row.join(",")),
    );
  }
  for (const wrong of [
    [all[1], all[0]],
    [all[0], all[0]],
  ])
    assert.throws(() => F.validate({ ...program, arrivals: wrong }));
  const bad = structuredClone(program);
  bad.scan.precision[0][0][0] = -1;
  assert.throws(() => F.validate(bad));
  const alternate = structuredClone(input);
  for (const pose of alternate.observation.slice(2))
    for (const i of program.scan.score_ids) pose[i][1] += 0.1;
  assert.deepEqual(report(F.outage(alternate)).estimate, trace.estimate);
  if (process.argv[3]) {
    const saved = fs
      .readFileSync(process.argv[3], "utf8")
      .trim()
      .split(/\r?\n/)
      .slice(1);
    assert.equal(saved.length, trace.estimate.length);
    let largest = 0;
    for (let t = 0; t < saved.length; t++) {
      const row = saved[t].split(",").map(Number);
      assert.equal(row.length, 1 + trace.estimate[t].length * 3);
      assert(Math.abs(row[0] - t * 0.01) < 1e-10);
      for (const [i, x] of trace.estimate[t].flat().entries())
        largest = Math.max(largest, Math.abs(row[1 + i] - x));
    }
    assert(largest < 1e-8);
    console.log("Peak native difference, metres", largest);
  }
  if (process.argv[4]) fs.writeFileSync(process.argv[4], log, { flag: "wx" });
  const score = (y) =>
    F.errors(input.trial, y, input.observation, program.scan.score_ids).mean;
  console.log("Timed replay", {
    scheduled: sufficient.length,
    lost: trace.lost,
    delayed: trace.delayed,
    gripOnlyFrames: trace.fallback,
    longest: trace.longest,
    mean: score(trace.estimate),
    uninterrupted: score(strict),
    base: score(open),
  });
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
