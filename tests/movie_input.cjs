// Exercise the decoder contract and the analytic sample dialog. This is
// a unit test with inert controls and no browser or operating-system UI.
"use strict";
const assert = require("node:assert/strict"),
  fs = require("node:fs");
require("../web/table/example.js");
for (const name of ["core", "reader", "feature", "plane", "capture"])
  require("../web/table/" + name + ".js");
const V = RF_VIDEO,
  K = RF_TABLE;
class Local extends EventTarget {
  constructor() {
    super();
    this.readyState = 2;
    this.duration = 5;
    this.videoWidth = 1600;
    this.videoHeight = 900;
  }
  set currentTime(v) {
    this.time = v;
    queueMicrotask(() => this.dispatchEvent(new Event("seeked")));
  }
  get currentTime() {
    return this.time ?? 0;
  }
  load() {
    if (this.src)
      queueMicrotask(() => this.dispatchEvent(new Event("loadeddata")));
  }
  removeAttribute() {
    this.src = null;
  }
  pause() {}
}
async function test() {
  let video;
  const abort = new AbortController();
  global.document = { createElement: () => (video = new Local()) };
  const clip = await V.openVideo(new Blob(["mock"]), abort.signal);
  assert.equal(clip.w, 960);
  assert.equal(clip.h, 540);
  assert.equal(clip.count, 20);
  for (let i = 0; i < clip.count; i++)
    await clip.draw(
      { drawImage: (m) => assert.equal(m.currentTime, i * 0.25) },
      i,
    );
  clip.release();
  abort.abort();
  assert(!video.src);
  if (!process.argv.includes("--canvas")) return;
  const lib = require("@napi-rs/canvas"),
    html = fs.readFileSync("web/table/index.html", "utf8");
  let doc, frames;
  const els = new Map();
  for (const item of html.matchAll(/ id="([A-Za-z0-9]+)"/g))
    els.set(item[1], {
      hidden: false,
      disabled: false,
      checked: false,
      value: "",
    });
  const $ = (id) => {
    assert(els.has(id), "missing element " + id);
    return els.get(id);
  };
  const stage = lib.createCanvas(768, 436);
  stage.getBoundingClientRect = () => ({
    left: 10,
    top: 12,
    width: stage.width,
    height: stage.height,
  });
  els.set("preview", stage);
  global.document = {
    getElementById: $,
    createElement: (name) => {
      assert.equal(name, "canvas");
      return lib.createCanvas(768, 436);
    },
  };
  global.requestAnimationFrame = (fn) => setImmediate(fn);
  const dialog = $("captureDialog");
  dialog.showModal = () => {
    dialog.open = true;
  };
  dialog.close = () => {
    dialog.open = false;
    dialog.onclose();
  };
  const run = K.engine(Buffer.from(RF_BUCKLE_WASM, "base64"));
  V.bind({
    load: (d, f) => {
      doc = d;
      frames = f;
    },
    run,
    pause: () => {},
  });
  $("newVideo").onclick();
  assert(dialog.open);
  await $("exampleVideo").onclick();
  assert(!$("clipReview").hidden, $("progressMsg").textContent);
  assert(!$("takeClip").disabled);
  stage.onclick({ clientX: 394, clientY: 145 });
  assert(!$("undoPoint").disabled);
  $("undoPoint").onclick();
  assert($("undoPoint").disabled);
  $("survey").onclick();
  assert(!$("surveyForm").hidden);
  $("tableWidth").value = "767";
  $("tableHeight").value = "435";
  for (const [x, y] of [
    [0, 0],
    [767, 0],
    [767, 435],
    [0, 435],
  ])
    stage.onclick({ clientX: x + 10.5, clientY: y + 12.5 });
  $("applySurvey").onclick();
  assert.equal(
    $("stepName").textContent,
    "Check the rectified trace",
    $("progressMsg").textContent,
  );
  assert($("caliper").readOnly);
  $("survey").onclick();
  assert.equal($("caliper").value, "544");
  $("ridgeClip").checked = true;
  $("ridgeClip").onchange();
  assert(!$("takeClip").disabled, $("progressMsg").textContent);
  await $("takeClip").onclick();
  assert(doc, $("progressMsg").textContent);
  assert(!dialog.open);
  assert.equal(frames.length, 48);
  assert.equal(doc.identification.ranked.length, 24);
  assert.equal(doc.capture.source, "example");
  assert.equal(doc.capture.survey, null);
  assert.equal(doc.capture.ridge, true);
  console.log(
    "48 private preview frames, guide and reset, plane calibration and confirmation tested.",
  );
}
test().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
