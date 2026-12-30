// Application logic, including the numerical payload actually distributed in the HTML.
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
require("../web/reach.js");
require("../web/scan.js");
require("../web/experiment.js");
require("../web/measure.js");
require("../web/beam.js");
require("../web/roll.js");
const html = fs.readFileSync("RealityForge.html", "utf8");
const files = JSON.parse(html.match(/window\.RF_FILES=({[^;]+});/)[1]);
const load = (name) => Buffer.from(files[name], "base64");
async function run() {
  for (const n of [
    "solver.wasm",
    "decision.wasm",
    "probe.wasm",
    "example.json",
    "fixture.json",
    "monitor.json",
    "shape.json",
    "scan.json",
    "beam.json",
    "beam.wasm",
    "banks.wasm",
  ])
    assert.deepEqual(load(n), fs.readFileSync("web/" + n));
  for (const n of [
    "kernel.js",
    "experiment.js",
    "measure.js",
    "reach.js",
    "scan.js",
    "view.js",
    "beam.js",
    "roll.js",
    "banks.js",
    "repeat.js",
    "app.js",
  ])
    assert(html.includes(fs.readFileSync("web/" + n, "utf8")));
  assert(!html.includes('src="kernel.js"'));
  await F.init(load("solver.wasm"), load("decision.wasm"), load("probe.wasm"));
  const proof = F.safeguard(
    [
      0.1633265778240902, 0.48564907696225734, 0.17862730261595675,
      0.1723970425976957,
    ],
    [
      [86, 46, 85, 7],
      [51, 64, 33, 41],
      [37, 44, 38, 91],
      [7, 73, 63, 37],
    ],
    [[55, 88, 50, 44]],
    10,
    3,
    3,
    0.35,
  );
  assert(Math.abs(proof.gain - 1.1469172094758069) < 1e-10);
  assert(Math.abs(proof.threshold - 42.26315789473684) < 1e-10);
  const lab = F.validate(JSON.parse(load("fixture.json")));
  const params = F.defaults(lab);
  const move = F.experiment(lab, { ...params, x: 20 });
  assert.deepEqual(
    lab.world.members.map((m) => m.model.settings),
    move.world.members.map((m) => m.model.settings),
  );
  const changed = F.experiment(lab, {
    ...params,
    forceSupport: true,
    ground: false,
    obstacle: false,
  });
  assert(
    changed.world.members.every(
      (m) => m.model.settings[4] === -1000 && m.model.settings[7] === 0,
    ),
  );
  assert(
    F.errors(lab.trial, F.replay(lab).mean, F.replay(changed).mean).mean > 0.5,
  );
  assert(Object.keys(lab.world.members).length === 6);
  const second = F.plan(lab, params, 6);
  assert(
    (second.conservative?.gain || 0) <= (second.robust?.value || 0) + 1e-6,
  );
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
  const shot = F.schedule(t, base);
  assert.equal(shot.from, 50);
  assert.equal(shot.marker, 15);
  const truth = F.grade(shot, d.observation);
  assert(truth.trigger_mm >= 0 && truth.online_mm >= 0);
  const change = structuredClone(base);
  change[shot.index][shot.marker] = shot.goal;
  const ideal = F.schedule(t, change);
  assert.equal(ideal.index, shot.index);
  assert.equal(F.grade(ideal, change).trigger_mm, 0);
  assert.throws(() => F.schedule(t, base, 0), /free/);
  const motion = F.experiment(d, { ...c, release: true }).trial;
  assert.throws(() => F.schedule(motion, base), /fixed grip/);
  const probe = plan.probe;
  const proposed = F.experiment(d, probe.action.settings, false);
  const sim = F.replay(proposed);
  const follow = {
    ...raw,
    source: { kind: "simulation" },
    xyz: sim.runs[0].xyz,
  };
  const observed = F.reading(follow, proposed.trial, probe);
  assert(Math.abs(observed.measurement_mm - probe.read[0]) < 1e-7);
  const updated = F.assimilate(c.weights, probe, observed);
  assert.notDeepEqual(updated.weights, c.weights);
  const personal = F.experiment(d, {
    ...c,
    weights: updated.weights,
    evidence: 1,
    receipts: [updated.receipt],
  });
  assert(!JSON.stringify(personal).includes("measurement_mm"));
  assert.notDeepEqual(F.replay(personal).mean, base);
  const wrong = structuredClone(follow);
  wrong.xyz[0][0][2] += 0.015;
  assert.throws(() => F.reading(wrong, proposed.trial, probe), /Reset/);
  const mismatch = structuredClone(follow);
  mismatch.xyz[probe.frame][probe.mark][probe.axis] = 1e1;
  assert.throws(() => F.reading(mismatch, proposed.trial, probe), /miss/);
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
