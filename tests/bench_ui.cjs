// State and rendering checks using inert controls. No layout engine is used.
"use strict";
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
require("../web/bench/model.js");
require("../web/bench/demo.js");
require("../web/bench/plot.js");
if (process.argv[2])
  global.RF_BENCH = JSON.parse(fs.readFileSync(process.argv[2]));
const dir = process.argv[3];
let width = 892,
  height = 412,
  create;
if (dir) {
  fs.mkdirSync(dir, { recursive: true });
  const { createCanvas, GlobalFonts } = require("@napi-rs/canvas");
  create = createCanvas;
  GlobalFonts.registerFromPath(
    "web/fonts/IBMPlexSans-Regular.woff2",
    "IBM Plex Sans",
  );
}
const tasks = new Map(),
  elements = new Map();
let seq = 0,
  stage;
global.requestAnimationFrame = (fn) => {
  tasks.set(++seq, fn);
  return seq;
};
global.cancelAnimationFrame = (id) => tasks.delete(id);
global.devicePixelRatio = 1;
global.ResizeObserver = class {
  observe() {}
};
const flush = () => {
  const all = Array.from(tasks.values());
  tasks.clear();
  all.forEach((fn) => fn(performance.now()));
};
class Element {
  constructor() {
    this.children = [];
    this.value = "";
    this.checked = false;
    this.attrs = {};
    this.textContent = "";
  }
  append(node) {
    this.children.push(node);
  }
  setAttribute(k, v) {
    this.attrs[k] = v;
  }
  get clientWidth() {
    return width;
  }
  get clientHeight() {
    return height;
  }
  getContext() {
    if (create) {
      stage = create(width, height);
      return stage.getContext("2d");
    }
    return new Proxy(
      {},
      {
        get() {
          return () => null;
        },
      },
    );
  }
}
global.document = {
  getElementById: (id) => {
    assert(elements.has(id), id);
    return elements.get(id);
  },
  addEventListener() {},
  createElement: () => new Element(),
};
for (const m of fs
  .readFileSync("web/bench/index.html", "utf8")
  .matchAll(/ id="(\w+)"/g))
  elements.set(m[1], new Element());
const $ = document.getElementById;
$("alternatives").checked = true;
$("channels").children = Array.from({ length: 6 }, () => new Element());
require("../web/bench/app.js");
flush();
assert(!$("notice").textContent);
function snap(name) {
  if (!create) return;
  const paper = create(width, height),
    context = paper.getContext("2d");
  context.fillStyle = "white";
  context.fillRect(0, 0, width, height);
  context.drawImage(stage, 0, 0);
  fs.writeFileSync(path.join(dir, name + ".png"), paper.toBuffer("image/png"));
}
const start = $("force").textContent;
assert(start !== "—" && $("world").disabled && !$("reveal").disabled);
snap("response");
$("reveal").onclick();
flush();
assert(!$("undo").disabled);
assert.match($("status").textContent, /refit/);
$("undo").onclick();
flush();
assert.equal($("force").textContent, start);
$("angle").value = "89";
$("angle").oninput();
flush();
assert.equal($("law").value, "bank");
assert.equal($("force").textContent, "—");
assert($("actual").hidden);
snap("simulated");
$("law").value = "phase";
$("law").onchange();
flush();
assert.equal($("force").textContent, start);
$("plan").value = "dense";
$("plan").onchange();
flush();
assert($("reveal").disabled);
$("reset").onclick();
flush();
width = 318;
height = 334;
$("channels").children[4].onclick();
flush();
assert.match($("current").textContent, /mN·m/);
snap("small");
$("zoom").onclick();
flush();
snap("zoom");
$("seek").value = 4999;
$("seek").oninput();
flush();
assert.match($("time").textContent, /99.98/);
snap("end");
$("play").onclick();
assert.equal($("play").textContent, "Pause");
$("play").onclick();
flush();
assert.equal($("play").textContent, "Play");
assert(!$("notice").textContent);
console.log("Bench bindings passed for", global.RF_BENCH.label);
