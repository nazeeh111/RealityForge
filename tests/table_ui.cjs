// Exercise inert controls, timed state and the drawing functions.
// This test uses no browser layout engine and sends no events to a window.
"use strict";
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
require("../web/table/example.js");
require("../web/table/core.js");
require("../web/table/draw.js");
require("../web/table/reader.js");
require("../web/table/plane.js");
require("../web/table/capture.js");
require("../web/table/choice.js");
require("../web/table/goal.js");
require("../web/table/stability.js");
require("../web/table/lens.js");
require("../web/table/project.js");
const dir = process.argv[2],
  dest = process.argv[3],
  F = globalThis.RF_TABLE;
if (dir)
  globalThis.RF_TABLE_DATA = JSON.parse(
    fs.readFileSync(path.join(dir, "session.json")),
  );
const d = globalThis.RF_TABLE_DATA;
const html = fs.readFileSync("web/table/index.html", "utf8");
const ids = Array.from(html.matchAll(/\bid="([^"]+)"/g), (m) => m[1]);
assert.equal(ids.length, new Set(ids).size, "Duplicate control id");
const frames = new Map(),
  elements = new Map();
let create,
  loadImage,
  token = 0,
  width = 938,
  height = 590;
if (dest) {
  fs.mkdirSync(dest, { recursive: true });
  const lib = require("@napi-rs/canvas");
  create = lib.createCanvas;
  loadImage = lib.loadImage;
  for (const g of ["Sans", "Mono"])
    lib.GlobalFonts.registerFromPath(
      "web/fonts/IBMPlex" + g + "-Regular.woff2",
      "IBM Plex " + g,
    );
}
class Node {
  constructor(id) {
    this.id = id;
    this.attrs = {};
    this.children = [];
    this.textContent = "";
    this.value = "";
    this.disabled = this.hidden = this.checked = false;
    this.style = {};
  }
  setAttribute(k, v) {
    this.attrs[k] = v;
  }
  setPointerCapture() {}
  appendChild(n) {
    this.children.push(n);
  }
  showModal() {
    this.open = true;
  }
  close() {
    this.open = false;
    this.onclose?.();
  }
  replaceChildren(...nodes) {
    this.children = nodes;
  }
  get clientWidth() {
    return width;
  }
  get clientHeight() {
    return this.id === "timeline" ? 70 : height;
  }
  querySelector(q) {
    const v = q.split('"')[1];
    let node = this.children.find((n) => n.value === v);
    if (!node) {
      node = new Node("option");
      node.value = v;
      this.children.push(node);
    }
    return node;
  }
  getBoundingClientRect() {
    return {
      left: 0,
      top: 0,
      width: this.clientWidth,
      height: this.clientHeight,
    };
  }
  getContext() {
    if (create) {
      if (
        !this.stage ||
        this.stage.width !== this.clientWidth ||
        this.stage.height !== this.clientHeight
      )
        this.stage = create(this.clientWidth, this.clientHeight);
      return this.stage.getContext("2d");
    }
    return new Proxy(
      {
        measureText: (t) => ({ width: 7 * t.length }),
        createLinearGradient: () => ({ addColorStop() {} }),
      },
      { get: (o, k) => (k in o ? o[k] : () => {}) },
    );
  }
}
for (const v of html.matchAll(/ id="([A-Za-z0-9]+)"/g))
  elements.set(v[1], new Node(v[1]));
const $ = (id) => {
  assert(elements.has(id), id);
  return elements.get(id);
};
$("leads").children = Array.from({ length: 4 }, (_, i) => new Node("lead" + i));
$("rate").value = "1";
global.document = {
  getElementById: $,
  createElement: (id) => new Node(id),
  addEventListener() {},
};
global.ResizeObserver = class {
  observe() {}
};
global.requestAnimationFrame = (f) => {
  frames.set(++token, f);
  return token;
};
global.cancelAnimationFrame = (id) => frames.delete(id);
function flush() {
  for (let i = 0; i < 5 && frames.size; i++) {
    const set = Array.from(frames.values());
    frames.clear();
    for (const fn of set) fn(performance.now());
  }
  assert(!$("notice").textContent, $("notice").textContent);
}
function snap(name, n = "field") {
  if (dest)
    fs.writeFileSync(
      path.join(dest, name + ".png"),
      $(n).stage.toBuffer("image/png"),
    );
}
const seek = (t) => {
  $("seek").value = String(t);
  $("seek").oninput();
  flush();
};
const change = (key, value) => {
  $(key).value = String(value);
  $(key).oninput();
  flush();
};
const select = (key, value) => {
  $(key).value = String(value);
  $(key).onchange();
  flush();
};
require("../web/table/app.js");
flush();
assert(!$("save").disabled);
const current = $("error").textContent;
assert.equal($("cameraLimit").hidden, d.kind !== "camera");
if (d.observations) assert(current !== "—");
snap("initial");
snap("trend", "timeline");
if (d.kind === "camera") {
  assert(!$("anchorBox").hidden);
  $("applyHub").onclick();
  assert.match($("hubReport").textContent, /both initial/);
  if (d.observations) {
    $("useHub").onclick();
    flush();
    assert.match($("hubReport").textContent, /one tracked hub/);
    assert.match($("hubReport").textContent, /Other four plugs/);
    $("undoHub").onclick();
    flush();
    assert.equal($("error").textContent, current);
  }
  $("hubX").value = "220";
  $("hubY").value = "775";
  $("applyHub").onclick();
  flush();
  assert.match($("hubReport").textContent, /one entered hub/);
  $("undoHub").onclick();
  flush();
  assert.equal($("error").textContent, current);
}
if (d.kind === "camera" && d.warning.some((r) => r.some(Boolean))) {
  assert(!$("diagnostic").hidden);
  $("jumpFlag").onclick();
  flush();
  assert(d.warning[+$("seek").value].some(Boolean));
  assert.match($("flag").textContent, /Check/);
}
if (d.paths.scan) {
  select("method", "recovery");
  assert.equal($("route").value, "0");
  change("memory", 0.85);
  assert.equal($("route").value, "0");
  assert.equal($("method").value, "live");
  select("method", "scan");
  seek(30);
  assert.match($("detail").textContent, /Reading/);
  assert($("format").querySelector('[value="program"]').disabled);
  snap("scan");
  select("method", "paired");
  assert(!$("showRef").hidden);
}
if (d.hypotheses && d.observations) {
  $("measure").onclick();
  flush();
  assert.equal($("route").value, "updated");
  assert.equal($("seek").value, "0");
  assert.match($("hypothesis").textContent, /Reweighted/);
  snap("point");
}
if (d.identification) {
  assert(!$("modelCard").hidden);
  $("planReading").onclick();
  flush();
  assert(!$("readingForm").hidden);
  assert.match($("readingText").textContent, /estimated model spread/);
  snap("reading");
  $("observedOffset").value = "0";
  $("applyReading").onclick();
  flush();
  assert.equal($("method").value, "measured");
  assert.match($("readingText").textContent, /Measured/);
  $("clearReading").onclick();
  flush();
  assert.equal($("method").value, "fitted");
  $("profile").value = "6";
  $("useProfile").onclick();
  flush();
  assert.equal($("method").value, "live");
  assert.equal($("material").value, d.identification.ranked[6].law.law);
}
select("method", "live");
const base = $("error").textContent;
seek(18);
change("bow", 28);
if (d.observations) assert.notEqual(base, $("error").textContent);
const after = $("error").textContent;
if (d.program.start[0].length > 1) {
  $("leads").children[3].onclick();
  flush();
  assert.equal($("error").textContent, after);
  assert.equal(+$("bow").value, 0);
  $("leads").children[1].onclick();
  flush();
  assert.equal(+$("bow").value, 28);
}
change("constraint", 0);
if (d.observations) assert.notEqual($("error").textContent, after);
select("material", "slider");
change("drag", 0.115);
change("turn", 20);
assert.equal($("error").textContent, "—");
assert($("showRef").hidden);
assert($("video").disabled);
assert.match($("badge").textContent, /Simulated/);
snap("changed");
$("clear").onclick();
flush();
if (d.observations) assert.notEqual($("error").textContent, "—");
$("closest").onclick();
flush();
assert.match($("detail").textContent, /Minimum/);
snap("closest");
width = 332;
height = 302;
$("other").checked = true;
$("other").onchange();
flush();
snap("narrow");
$("reset").onclick();
flush();
assert.equal($("error").textContent, current);
$("play").onclick();
assert.equal($("play").textContent, "Pause");
$("play").onclick();
assert.equal($("play").textContent, "Play");
console.log("Cable table controls", d.kind, current);
if (!d.plane) {
  width = 930;
  height = 540;
  $("squeeze").onclick();
  flush();
  assert(!$("buckling").hidden);
  assert.match($("buckleTitle").textContent, /Two possible/);
  $("inspectBend").onclick();
  flush();
  assert.match($("detail").textContent, /Inspect point/);
  snap("fork");
  select("side", 0);
  assert(+$("stretch").textContent.slice(0, -1) > 18);
  select("side", -1);
  assert(+$("stretch").textContent.slice(0, -1) < 15);
  $("restore").onclick();
  flush();
  assert.equal($("error").textContent, current);
}
async function planning() {
  if (d.kind !== "synthetic") return;
  $("squeeze").onclick();
  flush();
  seek(26);
  assert(!$("moveOpen").disabled);
  async function settle(pending) {
    let done = false;
    pending.then(() => (done = true));
    for (let i = 0; i < 220 && !done; i++) {
      flush();
      await Promise.resolve();
    }
    assert(done, "Plan did not finish");
    await pending;
  }
  await settle($("moveOpen").onclick());
  assert($("moveDialog").open);
  $("moveX").value = "280";
  $("moveY").value = "0";
  $("moveAim").onclick();
  assert(!$("moveReady").hidden, $("movePending").textContent);
  assert(!$("moveForm").hidden, $("moveAsk").textContent);
  assert.equal($("moveBefore").textContent, "87.3 mm");
  assert.equal($("moveAfter").textContent, "76.9 mm");
  snap("plan", "moveMap");
  $("moveKnown").onclick();
  assert.match($("moveDetails").textContent, /Simulated reading/);
  assert(Math.abs(+$("moveMeasure").value - 138.839628) < 1e-4);
  $("moveClear").onclick();
  change("moveX", 290);
  change("moveY", 28);
  $("moveAim").onclick();
  assert.match($("moveAsk").textContent, /perfect information/);
  assert.equal($("moveAfter").textContent, "101.4 mm");
  select("moveMetric", "regret");
  assert.equal($("moveAfter").textContent, "0.0 mm");
  assert.match($("moveDetails").textContent, /Worst target miss/);
  change("moveX", 280);
  change("moveY", 0);
  select("moveMetric", "miss");
  assert.match($("moveExact").textContent, /unit direction/);
  change("moveX", 281);
  assert($("moveSave").disabled && $("movePreview").disabled);
  $("movePreview").onclick();
  assert($("moveDialog").open);
  change("moveX", 280);
  $("moveAim").onclick();
  change("moveMeasure", "2.123456789");
  assert($("movePreview").disabled && $("moveSave").disabled);
  $("moveAccept").onclick();
  assert.equal($("moveMeasure").value, "2.123456789");
  change("moveMeasure", "");
  $("moveAccept").onclick();
  assert($("moveSave").disabled && $("movePreview").disabled);
  $("moveClear").onclick();
  select("moveRadius", "");
  assert($("moveReady").hidden && $("movePreview").disabled);
  select("moveRadius", 4);
  $("moveReach").value = "";
  await settle($("moveReach").onchange());
  select("moveMetric", "regret");
  assert(
    $("moveReady").hidden &&
      $("movePreview").disabled &&
      $("moveSave").disabled,
  );
  select("moveMetric", "miss");
  $("moveReach").value = "90";
  await settle($("moveReach").onchange());
  assert(!$("moveReady").hidden && !$("movePreview").disabled);
  $("moveMeasure").value = "500";
  $("moveAccept").onclick();
  assert($("movePreview").disabled);
  assert.match($("moveAdvice").textContent, /No model/);
  $("moveClear").onclick();
  assert(!$("movePreview").disabled);
  $("movePreview").onclick();
  flush();
  assert(!$("returnBar").hidden);
  assert.equal($("seek").value, "34");
  $("moveBack").onclick();
  flush();
  assert.equal($("seek").value, "26");
  assert($("returnBar").hidden);
  $("restore").onclick();
  flush();
  assert.equal($("error").textContent, current);
  console.log("Plan, mismatch, simulated branch and return verified.");
}
async function movie() {
  if (!dest || !dir || !d.plane) return;
  const src = fs.readFileSync(path.join(dir, "CableTable.html"), "utf8"),
    match = src.match(/globalThis\.RF_TABLE_FRAMES=(.*?)\s*;\n/);
  assert(match);
  const images = JSON.parse(match[1]);
  if (!images.length) return;
  assert.equal(images.length, d.program.ends.length);
  width = 1000;
  height = 750;
  const tick = Math.floor(images.length * 0.53);
  const photo = await loadImage(Buffer.from(images[tick], "base64"));
  const seq =
    d.paths.recovery ??
    F.engine(Buffer.from(global.RF_PLANAR_WASM, "base64"))(d.program).output;
  const layout = F.draw($("field"), {
    tick,
    photo,
    path: seq,
    program: d.program,
    doc: d,
    showRef: true,
    selected: d.program.start[0].length === 1 ? 0 : 1,
    selectedNode: 8,
    extent: F.bounds(seq),
    handle: d.program.start[0].length === 1 ? 0 : 1,
    ray: d.trace.recovery?.[tick],
  });
  assert(layout.v.video);
  snap("observed");
  console.log("Camera frame render", tick, "of", images.length);
}
planning()
  .then(movie)
  .catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
