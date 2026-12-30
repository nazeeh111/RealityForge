// Cross-check both distributions, the no-information control, and real
// counterfactual queries generated from a loaded reconstruction.
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
for (const m of [
  "experiment",
  "measure",
  "scan",
  "reach",
  "beam",
  "roll",
  "banks",
])
  require("../web/" + m + ".js");
const read = (n) => fs.readFileSync("web/" + n);
async function run() {
  const html = fs.readFileSync("RealityForge.html", "utf8");
  const payload = JSON.parse(html.match(/window\.RF_FILES=({[^;]+});/)[1]);
  const mod = Buffer.from(payload["banks.wasm"], "base64");
  assert.deepEqual(mod, read("banks.wasm"));
  await F.init(read("solver.wasm"), read("decision.wasm"), read("probe.wasm"));
  await F.initBanks(mod);
  const w = [
      [1, 0],
      [0, 1],
    ],
    c = [
      [0, 10],
      [10, 0],
    ];
  for (const bias of [0, 1, 6, 12]) {
    const r = F.runBanks(w, c, [[0, 0]], 6, bias, 0);
    assert(!r.measure);
    assert(Math.abs(r.upper - 5) < 1e-8);
  }
  const x = F.runBanks(w, c, [[-3, 3]], 6, 1, 1);
  assert(
    Math.abs(x.cut) < 1e-8 && x.measure && Math.abs(x.best - 10 / 3) < 1e-8,
  );
  assert(!F.runBanks(w, c, [[-3, 3]], 6, 1, 2).measure);
  assert.throws(() => F.runBanks(w, c, [[-3, 3]], 0, 1, 1));
  const many = Array.from({ length: 12 }, (_, i) =>
    Array.from({ length: 128 }, (_, j) => +(i === j)),
  );
  const seq = many.map((row) => row.map((v) => 1 - v));
  assert(
    Math.abs(
      F.runBanks(many, seq, [Array(128).fill(1)], 6, 0, 0).upper - 11 / 12,
    ) < 1e-8,
  );
  const name = process.argv[2] || "web/fixture.json";
  const input = F.validate(JSON.parse(fs.readFileSync(name, "utf8")));
  const params = F.defaults(input);
  const t = input.trial;
  const mark = t.chains[0][Math.floor(t.chains[0].length / 2)];
  const plan = F.plan(input, params, mark);
  const d = F.probeTable(plan, input, params, mark);
  assert.equal(d.queries.length, d.moves.length * 9);
  assert.equal(d.reset.driver.length, 2);
  assert(!JSON.stringify(d).includes("observation"));
  const options = {
    scope: "member",
    width: 6,
    bias: 2,
    price: 0,
    fee: 0,
    restrict: -1,
  };
  const all = [];
  for (const scope of ["member", "support", "loaded"]) {
    for (const fee of [0, 30]) {
      const design = F.designProbe(d, { ...options, scope, fee });
      const p = design.policy;
      console.log(
        scope,
        fee,
        p.fixed,
        p.upper,
        p.best,
        p.measure,
        p.site,
        p.cut,
        p.no,
        p.yes,
      );
      assert(p.upper <= p.fixed + 1e-7 && p.best <= p.fixed + 1e-7);
      if (p.measure) {
        const first = design.query.read.find((_, i) => d.prior[i] > 0);
        assert.equal(F.tryReading(design, 1e7).move, null);
        assert.equal(
          F.tryReading(design, first).move,
          first > p.cut ? p.yes : p.no,
        );
        design.answer = F.tryReading(design, first, "example");
      }
      all.push(design);
    }
  }
  const expensive = F.designProbe(d, { ...options, price: 1000, restrict: 0 });
  assert(!expensive.policy.measure);
  assert.throws(() => F.tryReading(expensive, 1));
  all.push(expensive);
  if (process.argv[3]) {
    const chosen = all.find((q) => q.policy.measure) || all[0];
    fs.writeFileSync(process.argv[3], JSON.stringify(chosen), { flag: "wx" });
  }
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
