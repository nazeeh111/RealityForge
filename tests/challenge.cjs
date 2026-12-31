const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
for (const m of [
  "measure",
  "reach",
  "experiment",
  "scan",
  "roll",
  "beam",
  "banks",
  "offset",
  "challenge",
])
  require("../web/" + m + ".js");

const samples = {};
const output = process.argv[3] === "-" ? console.error : console.log;
async function check(name, mark, k) {
  const d = F.validate(JSON.parse(fs.readFileSync(name)));
  const baseline = structuredClone(d);
  let c = F.defaults(d);
  const plan = F.plan(d, c, mark),
    table = F.probeTable(plan, d, c, mark),
    choice = F.challengeMove(table);
  const j = choice.move,
    trial = F.experiment(d, plan.plans[j].settings, false).trial;
  const program = (i) => F.experiment(d, plan.plans[i].settings, false).trial;
  const run = (plane, change) => {
    const result = F.supportCheck(table, trial, j, 10, plane, change);
    result.file.next = F.followPlan(result.file, result.world, program);
    return result;
  };
  const demo = run(null, null);
  const r = demo.file.result;
  assert.deepEqual(d, baseline);
  assert(demo.world);
  assert(demo.world.observation);
  assert(r.after.keep.includes(0));
  assert(demo.file.plane_mm <= r.upper - 2 + 1e-8);
  const raw = structuredClone(demo.file.answer.change);
  const manual = run(demo.file.plane_mm, raw);
  assert.deepEqual(manual.file.result, r);
  assert(!manual.world.observation);
  const noFit = run(null, [1e4, 1e4]);
  assert(!noFit.world && !noFit.file.result.before.keep.length);
  assert.throws(() => run(r.upper + 1, raw));
  assert.throws(() => run(null, [NaN, 1]));
  assert.throws(() => run(null, [1]));
  const q = demo.file.next;
  assert(q && q.move !== j);
  assert.equal(
    q.gap,
    Math.min(
      ...q.old.flatMap((u) =>
        q.added.map((v) =>
          Math.max(Math.abs(u[0] - v[0]), Math.abs(u[1] - v[1])),
        ),
      ),
    ),
  );
  assert.equal(q.disjoint, q.gap > 20 + 2e-8);
  const follow = F.followAnswer(demo.file, demo.world, null);
  assert(follow.world?.observation);
  assert.throws(() => F.followAnswer(demo.file, demo.world, [0, 0]));
  const confirm = F.followAnswer(
    manual.file,
    manual.world,
    follow.file.follow.change,
  );
  assert(!confirm.world.observation);
  assert.deepEqual(overview(follow), overview(confirm));
  function overview(r) {
    return [r.file.follow.live, r.world.world.weights];
  }
  const reject = F.followAnswer(manual.file, manual.world, [9999, 9999]);
  assert(!reject.world && !reject.file.follow.live.length);
  assert.throws(() => F.followAnswer(manual.file, manual.world, [42, NaN]));
  assert.throws(() => F.followAnswer(noFit.file, noFit.world, [0, 1]));
  assert.deepEqual(d, baseline);
  output(
    "repeat",
    table.moves[q.move].title,
    q.frame,
    q.gap,
    q.disjoint,
    "live",
    follow.file.follow.live,
  );
  const observed = F.replay(demo.world).mean;
  const err = F.errors(trial, observed, demo.world.observation).mean;
  if (k === 1) {
    assert.equal(choice.title, "Move right");
    assert.equal(r.before.keep.length, 0);
    assert(Math.min(...r.before.gap) > 70);
  }
  if (k === 0) assert(r.before.keep.length);
  output(
    k,
    choice.title,
    "drop",
    choice.drop,
    "shelf",
    demo.file.plane_mm,
    "change",
    raw,
    "before",
    Math.min(...r.before.gap),
    r.before.keep,
    "after",
    r.after.keep,
    "synthetic error",
    err,
  );
  if (process.argv[3])
    for (const [label, obj] of Object.entries({
      demo,
      manual,
      noFit,
      follow,
      confirm,
      reject,
    })) {
      if (process.argv[3] === "-") {
        samples[k + "-" + label] = obj;
        continue;
      }
      fs.writeFileSync(
        process.argv[3] + "/" + k + "-" + label + ".json",
        JSON.stringify(obj),
        { flag: "wx" },
      );
    }
}
async function main() {
  await F.init(
    ...["solver", "decision", "probe"].map((k) =>
      fs.readFileSync("web/" + k + ".wasm"),
    ),
  );
  await check("web/example.json", 5, 0);
  await check("web/fixture.json", 6, 1);
  if (process.argv[2]) await check(process.argv[2], 6, 2);
  if (process.argv[3] === "-") process.stdout.write(JSON.stringify(samples));
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
