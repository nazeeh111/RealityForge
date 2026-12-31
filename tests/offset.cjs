const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
for (const name of [
  "experiment",
  "measure",
  "scan",
  "reach",
  "beam",
  "roll",
  "banks",
  "offset",
])
  require("../web/" + name + ".js");
const options = { bias: 25, width: 2, fee: 0 };
const mock = {
  prior: [0.5, 0, 0.5],
  moves: [
    { distance: [0, 5, 8], contact: [0, 0, 0] },
    { distance: [6, 9, 0], contact: [0, 0, 0] },
  ],
  queries: [
    { move: 0, axis: 2, read: [10, 9, 0] },
    { move: 1, axis: 2, read: [0, 9, 10] },
  ],
};
const r = F.offsetResult(mock, options);
assert.deepEqual(r.active, [0, 2]);
assert.equal(r.single.diameter, 8);
assert.equal(r.pair.diameter, 0);
assert.equal(r.pair.radius, 5);
assert.equal(r.choice.regret, 6);
assert.deepEqual(F.offsetResult(mock, options, [18, 8]).retained, [0]);
assert.equal(F.offsetResult(mock, options, [1000, 1000]).choice, null);
assert.equal(
  F.offsetResult(mock, { ...options, width: 5 }, [0, 0]).retained.length,
  2,
);
const d = F.offsetResult(mock, { ...options, width: 8 });
assert.deepEqual(
  F.offsetResult(mock, { ...options, width: 8 }, d.pair.witness.values)
    .retained,
  [0, 2],
);
for (const x of [undefined, false, "5", Infinity, -1])
  assert.throws(() => F.offsetResult(mock, { ...options, bias: x }));
assert.throws(() => F.offsetResult(mock, options, [0, NaN]));
assert.throws(() =>
  F.offsetFile(mock, options, { source: "example", values: [0, 0], model: 0 }),
);
assert.throws(() => F.offsetResult({ ...mock, prior: [1, 0, 0] }, options));
async function run() {
  await F.init(
    ...["solver", "decision", "probe"].map((k) =>
      fs.readFileSync("web/" + k + ".wasm"),
    ),
  );
  const files = [
    "web/example.json",
    "web/fixture.json",
    ...process.argv.slice(2, 3),
  ];
  for (const [j, f] of files.entries()) {
    const w = F.validate(JSON.parse(fs.readFileSync(f, "utf8")));
    const settings = F.defaults(w),
      mark =
        j === 0
          ? 5
          : w.trial.chains[0][Math.floor(w.trial.chains[0].length / 2)];
    const menu = F.plan(w, settings, mark);
    const table = F.probeTable(menu, w, settings, mark);
    const out = F.offsetFile(table, options);
    const { single, pair, active } = out.result;
    const qs = pair.indices.map((i) => table.queries[i]);
    assert.equal(qs[0].axis, qs[1].axis);
    assert.notEqual(qs[0].move, qs[1].move);
    assert(pair.diameter <= single.diameter + 1e-6);
    assert(!JSON.stringify(out).includes('"observation"'));
    console.log(
      "Pair",
      j,
      table.mark,
      single.diameter,
      pair.diameter,
      pair.remaining,
      qs.map((q) => [table.moves[q.move].title, q.frame, q.axis]),
    );
    for (const i of active)
      for (const bias of [-25, 0, 25])
        for (const v of [-2, 2])
          for (const z of [-2, 2]) {
            assert(
              F.offsetResult(table, options, [
                qs[0].read[i] + bias + v,
                qs[1].read[i] + bias + z,
              ]).retained.includes(i),
            );
          }
    const responses = qs.map((q) => q.read[active[0]]);
    const ans = F.offsetFile(table, options, {
      source: "example",
      model: active[0],
      values: responses,
    });
    const none = F.offsetFile(table, options, {
      source: "manual",
      values: [1e5, 1e5],
    });
    assert(!none.result.choice);
    console.log(
      "Example",
      j,
      responses,
      ans.result.retained,
      ans.result.choice,
      table.moves[ans.result.choice.move].title,
    );
    if (process.argv[3])
      for (const [n, value] of Object.entries({ out, ans, none })) {
        fs.writeFileSync(
          process.argv[3] + "/" + j + "-" + n + ".json",
          JSON.stringify(value),
          { flag: "wx" },
        );
      }
  }
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
