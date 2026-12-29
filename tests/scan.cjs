const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
require("../web/scan.js");
require("../web/experiment.js");
async function run() {
  await F.init(
    ...["solver", "decision", "probe"].map((k) =>
      fs.readFileSync("web/" + k + ".wasm"),
    ),
  );
  const doc = F.validate(
    JSON.parse(fs.readFileSync(process.argv[2] || "web/scan.json")),
  );
  const { trial: t, scan: m } = doc;
  const base = F.replay(doc).hybrid;
  const packets = F.scanPackets(doc);
  const estimate = (z) => F.scanEstimate(t, m, doc.world.rest, base, z);
  const actual = estimate(packets);
  assert.equal(packets.length, t.driver.length - 3);
  const bad = structuredClone(doc);
  bad.scan.score_ids.push(m.sites[0]);
  assert.throws(() => F.validate(bad));
  for (const sd of [-1, 101, "3", NaN, true, null])
    assert.throws(() =>
      F.validate({ ...doc, scan: { ...m, sensor_sd_mm: sd } }),
    );
  assert.throws(() => estimate(packets.slice(1)));
  for (const f of [3, 8, 21, 64, 181].filter((f) => f < t.driver.length)) {
    const inputs = structuredClone(packets);
    for (let j = f - 3; j < inputs.length; j++) inputs[j][0] += 0.035;
    const altered = estimate(inputs);
    assert.deepEqual(altered.slice(0, f), actual.slice(0, f));
    assert.notDeepEqual(altered.slice(f), actual.slice(f));
  }
  const expr = F.validate(F.scanProgram(doc));
  assert(!expr.observation && !expr.hybrid);
  assert.deepEqual(F.replay(expr).hybrid, base);
  const history = F.scanCSV(doc, true);
  assert.deepEqual(F.scanLog(expr, history), packets);
  for (const malformed of [
    history.replace("\n2,", "\n3,"),
    history.replace("\n2,", "\n2,91,"),
    history.replace("\n2,", "\n2,0x1"),
    F.scanCSV(expr, false),
    history + "1,2,3,4,5\n",
  ])
    assert.throws(() => F.scanLog(expr, malformed));
  const loaded = F.validate({ ...expr, stream: F.scanLog(expr, history) });
  assert.deepEqual(F.scanPackets(loaded), packets);
  assert.deepEqual(F.scanProgram(loaded), expr);
  if (!doc.source.separate_sensor)
    assert.throws(() => F.validate({ ...doc, stream: packets }));
  const separate = F.validate({
    ...doc,
    source: { ...doc.source, separate_sensor: true },
    stream: packets.map((v) => F.add(v, [0.002, 0, 0])),
  });
  assert.deepEqual(F.scanPackets(separate), separate.stream);
  assert.notDeepEqual(estimate(F.scanPackets(separate)), actual);
  assert.equal(history.trim().split("\n").length, packets.length + 1);
  const changed = structuredClone(doc);
  changed.observation
    .slice(2)
    .forEach((p) => m.score_ids.forEach((i) => p[i].fill(-3)));
  assert.deepEqual(F.scanPackets(changed), packets);
  assert.deepEqual(F.scanProgram(changed), expr);
  const mean = (p) => F.errors(t, p, doc.observation, m.score_ids).mean;
  console.log(
    "Never observed",
    m.score_ids.length,
    "points.",
    mean(base),
    mean(actual),
    "mm. Camera",
    F.scanMarker(doc),
  );
  if (process.argv[3]) {
    const csv = fs
      .readFileSync(process.argv[3], "utf8")
      .trim()
      .split(/\r?\n/)
      .slice(1);
    assert.equal(csv.length, actual.length);
    let largest = 0;
    for (const [i, v] of actual.entries()) {
      const a = csv[i].split(",").map(Number).slice(1);
      for (const [j, z] of v.flat().entries())
        largest = Math.max(largest, Math.abs(z - a[j]));
    }
    console.log("Largest native difference in metres", largest);
    assert(largest < 1e-8);
  }
  if (process.argv[4]) {
    const dir = process.argv[4];
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, "program.json"), JSON.stringify(expr));
    fs.writeFileSync(path.join(dir, "stream.csv"), history);
  }
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
