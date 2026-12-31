"use strict";
// Draw the actual competing trajectories into local memory. No browser or camera.
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const { createCanvas } = require("@napi-rs/canvas");
const F = require("../web/kernel.js");
for (const id of [
  "measure",
  "reach",
  "experiment",
  "beam",
  "roll",
  "banks",
  "challenge",
])
  require("../web/" + id + ".js");
global.window = { Forge: F, devicePixelRatio: 1 };
let disposed = 0;
global.ResizeObserver = class {
  observe() {}
  disconnect() {
    disposed++;
  }
};
require("../web/view.js");
async function run() {
  await F.init(
    ...["solver", "decision", "probe"].map((n) =>
      fs.readFileSync("web/" + n + ".wasm"),
    ),
  );
  const d = F.validate(JSON.parse(fs.readFileSync("web/fixture.json"))),
    c = F.defaults(d),
    plan = F.plan(d, c, 6),
    table = F.probeTable(plan, d, c, 6);
  const program = (i) => F.experiment(d, plan.plans[i].settings, false).trial;
  const j = F.challengeMove(table).move;
  const { world, file } = F.supportCheck(table, program(j), j, 10, null, null);
  file.next = F.followPlan(file, world, program);
  assert.equal(table.moves[file.next.move].title, "Sweep");
  assert.equal(file.next.frame, 112);
  assert(file.next.disjoint);
  assert(Math.abs(file.next.gap - 29.75671) < 1e-4);
  for (const [w, h] of [
    [584, 308],
    [290, 200],
  ]) {
    const canvas = createCanvas(w, h),
      slider = {};
    Object.assign(canvas, {
      clientWidth: w,
      clientHeight: h,
      style: {},
      addEventListener() {},
      setAttribute() {},
    });
    const node = (tag) =>
      tag === "canvas"
        ? canvas
        : tag === "input"
          ? Object.assign(slider, { setAttribute() {} })
          : { append() {} };
    const dispose = F.followScene(node("div"), file, world, program, {
      node,
      button() {},
    });
    const data = canvas.toBuffer("image/png");
    assert(data.length > 2200);
    assert.equal(slider.value, "112");
    slider.value = "1";
    slider.oninput();
    assert.notDeepEqual(canvas.toBuffer("image/png"), data);
    if (process.argv[2])
      fs.writeFileSync(process.argv[2] + "/shelf-" + w + ".png", data, {
        flag: "wx",
      });
    dispose();
    console.log("Shelf comparison", w, h, data.length);
  }
  assert.equal(disposed, 2);
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
