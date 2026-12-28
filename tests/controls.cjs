// Application logic, including the numerical payload actually distributed in the HTML.
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
require("../web/experiment.js");
const html = fs.readFileSync("RealityForge.html", "utf8");
const files = JSON.parse(html.match(/window\.RF_FILES=({[^;]+});/)[1]);
const load = (name) => Buffer.from(files[name], "base64");
async function run() {
  for (const n of ["solver.wasm", "decision.wasm", "example.json"])
    assert.deepEqual(load(n), fs.readFileSync("web/" + n));
  for (const n of ["kernel.js", "experiment.js", "view.js", "app.js"])
    assert(html.includes(fs.readFileSync("web/" + n, "utf8")));
  assert(!html.includes('src="kernel.js"'));
  await F.init(load("solver.wasm"), load("decision.wasm"));
  const d = F.validate(JSON.parse(load("example.json"))),
    t = d.trial;
  const c = F.defaults(d);
  const forecast = (cfg) => {
    const plan = F.experiment(d, { ...c, ...cfg });
    assert(!("observation" in plan) && !("hybrid" in plan));
    return F.replay(F.validate(plan)).mean;
  };
  const base = forecast({});
  for (const cfg of [
    { length: 1.07 },
    { bend: 2 },
    { drag: 0.1 },
    { section: 1.4, span: 3 },
    { pins: [13] },
    { ground: true, floor: 0.235 },
    { obstacle: true, radius: 0.09 },
    { gravity: 1.2 },
    { x: 44 },
    { release: true },
    { member: 1 },
  ]) {
    const y = forecast(cfg);
    assert.deepEqual(y.slice(0, 2), base.slice(0, 2));
    assert(F.errors(t, y, base).mean > 0.01, JSON.stringify(cfg));
  }
  assert.deepEqual(F.grips(t), [
    [0, 1],
    [9, 10],
  ]);
  const pinMove = F.experiment(d, {
    ...c,
    pins: [13],
    program: "reset",
    z: 65,
    start: 0,
    duration: 0.5,
  }).trial;
  assert.equal(pinMove.driver.at(-1)[13][0], 1);
  assert.deepEqual(pinMove.driver.at(-1)[13].slice(1), t.start[1][13]);
  assert.equal(pinMove.driver.at(-1)[0][3], t.start[1][0][2] + 0.065);
  const raw = {
    format: "realityforge.capture/1",
    label: "calibrated",
    chains: t.chains,
    dt: t.dt,
    grips: [0, 1, 9, 10],
    xyz: d.observation,
    up: "z",
    units: "m",
  };
  const a = F.fromCapture(raw);
  const mod = structuredClone(raw);
  mod.xyz[42][6][2] += 5;
  const b = F.fromCapture(mod);
  assert.deepEqual(a.world, b.world);
  assert.deepEqual(F.replay(a).mean, F.replay(b).mean);
  const plan = F.plan(d, c, 13);
  console.log(
    "Synthetic action, nominal and bias-protected value in mm",
    plan.rank.title,
    plan.probe?.value,
    plan.robust?.value,
  );
  assert(
    plan.probe.value > 0 && plan.probe.value <= plan.decision.regret + 1e-8,
  );
  assert((plan.robust?.value || 0) <= plan.probe.value + 1e-8);
  assert.throws(() => F.plan(d, c, 0), /free/);
  assert.throws(() => F.update([1, 0], [0, 1]), /outside/);
  assert.deepEqual(F.update([0.4, 0.6], [0, 1]), [0, 1]);
  assert(
    !F.protectedReading(
      [0.5, 0.5],
      [
        [0, 10],
        [10, 0],
      ],
      [{ read: [5, 6] }],
    ),
  );
  const split = F.protectedReading(
    [0.5, 0.5],
    [
      [0, 10],
      [10, 0],
    ],
    [{ read: [5, 50] }],
  );
  assert.equal(split.value, 5);
  assert.equal(split.no, 0);
  assert.equal(split.yes, 1);
  const bad = structuredClone(d);
  bad.trial.driver[9][2][3] = 1;
  assert.throws(() => F.validate(bad), /zeroed/);
  console.log(
    "Editor controls, provenance, planning and portable assets passed.",
  );
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
