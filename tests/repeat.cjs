// Mechanical replay and complete instrument-repeat interface. No browser.
const assert = require("node:assert/strict"),
  fs = require("node:fs");
const F = require("../web/kernel.js");
for (const name of ["experiment", "beam", "scan", "reach", "repeat"])
  require("../web/" + name + ".js");
const get = (n) => fs.readFileSync("web/" + n);
const close = (v, w, e = 1e-6) => assert(Math.abs(v - w) < e, v + " vs " + w);
const save = (n, v) => fs.writeFileSync(n, JSON.stringify(v), { flag: "wx" });
async function main() {
  await F.init(...["solver", "decision", "probe"].map((n) => get(n + ".wasm")));
  const d = F.validate(JSON.parse(get("example.json")));
  const original = JSON.stringify(d);
  const q = F.missedGrip(d);
  const { capture, program, report: r } = q.packet;
  assert.equal(JSON.stringify(d), original);
  assert(!("observation" in program));
  assert(!("hybrid" in program));
  close(r.travel_max_mm, 40, 0.001);
  assert.equal(r.imputed, 24);
  assert.equal(r.grips.length, 4);
  assert.equal(r.steps, 321);
  const { reset_mm, motion_mm, remaining_mm } = r.contributions;
  close(reset_mm + motion_mm + remaining_mm, r.entries[0].mm);
  assert(motion_mm > 1);
  console.log(
    "Synthetic offset",
    r.entries.map((v) => v.mm),
    r.contributions,
  );
  F.validate(q.actual);
  assert.deepEqual(q.actual.trial.start, capture.xyz.slice(0, 2));
  assert(q.actual.trial.observed.every((v) => v.every(Boolean)));
  const ext = structuredClone(capture);
  for (const r of ext.xyz.slice(2))
    for (const j of q.packet.report.free) r[j][0] += 0.024;
  const v = F.compareRepeat(program, ext);
  assert.deepEqual(v.paths, q.paths);
  assert.notEqual(v.packet.report.entries[0].mm, r.entries[0].mm);
  const same = F.compareRepeat(F.frozenProgram(d), capture);
  close(same.packet.report.travel_max_mm, 0);
  close(same.packet.report.contributions.motion_mm, 0);
  for (const [field, value] of [
    ["dt", 0.03],
    ["grips", [0, 10]],
    ["chains", [[0, 1, 2]]],
    ["xyz", capture.xyz.slice(1)],
    ["units", "mm"],
  ]) {
    assert.throws(() =>
      F.compareRepeat(program, { ...capture, [field]: value }),
    );
  }
  const renamed = structuredClone(program);
  renamed.trial.driver[7][0] = [0, 0, 0, 0];
  assert.throws(() => F.frozenProgram(renamed), /same grips/);
  const x = structuredClone(capture);
  x.xyz[8][3][0] = NaN;
  assert.throws(() => F.compareRepeat(program, x), /finite/);
  const csv = [
    "time_s," +
      capture.xyz[0]
        .flatMap((_, i) => ["x", "y", "z"].map((k) => i + "." + k))
        .join(","),
    ...capture.xyz.map((row, k) =>
      [k * capture.dt, ...row.flat().map((v) => v * 1000)].join(","),
    ),
  ].join("\n");
  const parsed = F.repeatCapture(program, csv, "mm");
  close(parsed.xyz[19][6][1], capture.xyz[19][6][1]);
  assert.throws(() => F.repeatCapture(program, csv, "m"), /100 m/);
  const offset = structuredClone(capture);
  for (const row of offset.xyz) for (const p of row) p[0] += 0.01;
  const altered = F.compareRepeat(d, offset);
  close(altered.packet.report.start_max_mm, 10);
  close(altered.packet.report.travel_max_mm, 0);
  close(altered.packet.report.contributions.motion_mm, 0);
  const a = altered.actual.world.members[1].model.latent;
  close(a[0][0][0], d.world.members[1].model.latent[0][0][0] + 0.01);
  if (process.argv[2]) save(process.argv[2], q.packet);
  if (process.argv[3]) {
    const real = F.validate(JSON.parse(fs.readFileSync(process.argv[3])));
    const t = real.trial;
    const data = {
      format: "realityforge.capture/1",
      label: "Metric repeat",
      units: "m",
      up: "z",
      chains: t.chains,
      source: { kind: "recorded" },
      dt: t.dt,
      grips: t.driver[0].flatMap((p, i) => (p[0] ? [i] : [])),
      xyz: real.observation,
    };
    const check = F.compareRepeat(real, data);
    close(check.packet.report.entries[0].mm, real.metrics.mm);
    close(check.packet.report.contributions.motion_mm, 0);
    close(check.packet.report.contributions.reset_mm, 0);
    console.log("Recorded", check.packet.report.entries[0]);
    if (process.argv[4]) save(process.argv[4], check.packet);
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
