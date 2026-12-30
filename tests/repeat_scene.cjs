"use strict";
// Exercise the actual repeat scene outside a browser, in memory. The only
// input for these visual checks is the synthetic release example.
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const { createCanvas } = require("@napi-rs/canvas");
const F = require("../web/kernel.js");
for (const id of ["experiment", "beam", "reach", "repeat"])
  require("../web/" + id + ".js");
global.window = { Forge: F, devicePixelRatio: 1 };
global.ResizeObserver = class {
  observe() {}
  disconnect() {}
};
require("../web/view.js");
function surface(w, h) {
  const fields = new Map();
  const node = (tag, text) => {
    if (tag === "canvas") {
      const el = createCanvas(w, h);
      Object.assign(el, {
        clientWidth: w,
        clientHeight: h,
        style: {},
        addEventListener() {},
        setAttribute() {},
      });
      fields.set("canvas", el);
      return el;
    }
    return {
      textContent: text || "",
      setAttribute() {},
      append() {},
      set id(key) {
        fields.set(key, this);
      },
    };
  };
  const button = (text, fn) => {
    const el = node("button", text);
    el.onclick = fn;
    return el;
  };
  return { fields, node, button };
}
async function run() {
  await F.init(
    ...["solver", "decision", "probe"].map((n) =>
      fs.readFileSync("web/" + n + ".wasm"),
    ),
  );
  const r = F.missedGrip(JSON.parse(fs.readFileSync("web/example.json")));
  for (const [w, h] of [
    [476, 320],
    [310, 220],
  ]) {
    const ui = surface(w, h),
      dialog = { open: true };
    F.repeatPanel(ui.node("div"), r, { ...ui, dialog });
    const c = ui.fields.get("canvas"),
      slider = ui.fields.get("repeat-time");
    const a = c.toBuffer("image/png");
    assert(a.length > 3000);
    slider.value = "0";
    slider.oninput();
    assert.notDeepEqual(c.toBuffer("image/png"), a);
    dialog.onclose();
    console.log(w, h, a.length, "bytes");
    if (process.argv[2])
      fs.writeFileSync(process.argv[2] + "/repeat-" + w + ".png", a, {
        flag: "wx",
      });
  }
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
