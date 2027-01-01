// Direct unit tests of the editor bindings. Elements and the scene sink below
// are inert test doubles. This checks state and control flow, not browser layout.
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const F = require("../web/kernel.js");
require("../web/reach.js");
require("../web/scan.js");
require("../web/experiment.js");
require("../web/measure.js");
require("../web/beam.js");
require("../web/roll.js");
require("../web/banks.js");
require("../web/offset.js");
require("../web/challenge.js");
require("../web/witness.js");
require("../web/repeat.js");

const elements = new Map(),
  buttons = [],
  queue = new Map(),
  files = [];
let tick = 1,
  scene;
global.requestAnimationFrame = (callback) => {
  queue.set(tick, callback);
  return tick++;
};
global.cancelAnimationFrame = (key) => queue.delete(key);
global.ResizeObserver = class {
  observe() {}
};
const later = global.setTimeout;
global.setTimeout = (f, d) => later(f, d).unref();

class Control {
  constructor(name) {
    this.tagName = name.toUpperCase();
    this.value = "";
    this.contents = [];
    this.style = {};
    this.attributes = {};
    this.dataset = {};
    this.classList = { toggle() {}, remove() {} };
    this.open = false;
    this.clientWidth = 0;
    this.clientHeight = 0;
  }
  set id(k) {
    this.key = k;
    elements.set(k, this);
  }
  get id() {
    return this.key;
  }
  get children() {
    return this.contents.filter((v) => v instanceof Control);
  }
  get textContent() {
    return this.contents
      .map((x) => (x instanceof Control ? x.textContent : x))
      .join("");
  }
  set textContent(v) {
    this.contents = [String(v)];
  }
  get innerHTML() {
    return this.textContent;
  }
  set innerHTML(x) {
    this.contents = [x];
  }
  setAttribute(k, v) {
    this.attributes[k] = String(v);
  }
  getAttribute(k) {
    return this.attributes[k];
  }
  append(...x) {
    this.contents.push(...x);
    if (this.tagName === "SELECT" && this.contents.length === 1)
      this.value = this.contents[0].value;
  }
  replaceChildren(...x) {
    this.contents = [...x];
  }
  insertAdjacentHTML() {}
  querySelector(s) {
    if (s === 'option[value="hybrid"]')
      return this.contents.find((x) => x.value === "hybrid");
    throw Error(s);
  }
  getContext() {
    return {};
  }
  showModal() {
    this.open = true;
  }
  close() {
    this.open = false;
  }
  click() {
    if (this.tagName === "A") {
      files.push([this.download, this.href]);
      return;
    }
    if (!this.disabled) this.onclick?.({ target: this });
  }
  *descendants() {
    for (const v of this.contents)
      if (v instanceof Control) {
        yield v;
        yield* v.descendants();
      }
  }
}
const source = fs.readFileSync("web/index.html", "utf8");
for (const [tag, name] of source.matchAll(/<(\w+)\b[^>]*>/g)) {
  const el = new Control(name);
  for (const [, attr, v] of tag.matchAll(/([\w-]+)="([^"]*)"/g)) {
    el.setAttribute(attr, v);
    if (attr === "id") {
      assert(!elements.has(v));
      el.id = v;
    }
    if (attr.startsWith("data-")) el.dataset[attr.slice(5)] = v;
  }
  if (Object.keys(el.dataset).length) buttons.push(el);
}
const $ = (k) => {
  const el = elements.get(k);
  assert(el, "Missing HTML ID " + k);
  return el;
};
const tab = (k) => buttons.find((x) => x.dataset.tab === k).click();
const hit = (id, label) => {
  const el = [...$(id).descendants()].find(
    (x) => x.tagName === "BUTTON" && x.textContent.includes(label),
  );
  assert(el, "No " + label + " in " + $(id).textContent.slice(0, 125));
  el.click();
};
global.document = {
  getElementById: $,
  createElement: (name) => new Control(name),
  querySelector: (s) => {
    assert.equal(s, ".scroll");
    return {};
  },
  querySelectorAll: (s) => {
    const tag = s.match(/^\[data-(\w+)\]$/);
    assert(tag);
    return buttons.filter((x) => x.dataset[tag[1]]);
  },
};
F.RigView = class {
  fit(t) {
    this.span = 0.75;
    this.t = t;
  }
  home() {}
  zoomBy() {}
  draw() {
    scene = this.scene;
  }
};
const html = fs.readFileSync("RealityForge.html", "utf8");
const packed = JSON.parse(html.match(/window\.RF_FILES=({[^;]+});/)[1]);
packed["session.json"] = packed["example.json"];
global.window = { Forge: F, RF_FILES: packed };
global.devicePixelRatio = 1;
const flush = () => {
  const callbacks = Array.from(queue.values());
  queue.clear();
  for (const f of callbacks) f(0);
};
const check = () =>
  assert.notEqual(
    $("notice").style.background,
    "#852f21",
    $("notice").textContent,
  );
async function load(label, match) {
  $("open").click();
  hit("dialogBody", label);
  await new Promise(setImmediate);
  check();
  assert.match($("name").textContent, match);
}
async function run() {
  require("../web/app.js");
  for (let i = 0; i < 500 && !scene; i++) {
    await new Promise((resolve) => later(resolve, 12));
    check();
  }
  assert(scene?.pose && scene?.ref);
  const frame = scene.pose;
  $("step").click();
  assert.notDeepEqual(scene.pose, frame);
  $("rewind").click();
  assert.equal(+$("scrub").value, 0);
  $("scrub").oninput({ target: { value: "27" } });
  assert.equal(+$("scrub").value, 27);
  tab("inspect");
  assert($("inspect").textContent.includes("Extra distance"));
  hit("inspect", "Can reweighting fix this?");
  check();
  const witness = () => $("witness-report").textContent;
  assert.match(witness(), /12.260 to 12.263 mm/);
  assert.match(witness(), /at least 301 frames/);
  assert.match(witness(), /Removing any one free track/);
  assert.match(witness(), /shift is unrestricted/);
  assert.match(witness(), /grip histories/);
  hit("witness-report", "Save private verification case");
  assert.equal(files.at(-1)[0], "verification.private.json");
  const bound = $("witness-tolerance");
  for (const [input, state] of [
    ["", "up to three decimals"],
    ["12.261", "unresolved"],
    ["13", "A fixed blend fits"],
    ["10", "Recheck P13"],
    ["5", "cannot explain"],
  ]) {
    bound.value = input;
    bound.oninput();
    assert.doesNotMatch(witness(), /Save private/);
    hit("dialogBody", "Check tolerance");
    assert(witness().includes(state), witness());
  }
  hit("witness-report", "P13 · frame 107");
  assert.equal(+$("scrub").value, 107);
  assert.equal(+$("point").value, 13);
  assert(!$("modal").open);
  $("point").onchange({ target: { value: "5" } });
  $("scrub").oninput({ target: { value: "27" } });
  check();
  hit("inspect", "Compare a repeat");
  check();
  hit("dialogBody", "Save forecast inputs first");
  assert.equal(files.at(-1)[0], "repeat-model.json");
  hit("dialogBody", "Try a 40 mm grip miss");
  check();
  assert.match($("dialogBody").textContent, /Simulation exercise/);
  assert.match($("dialogBody").textContent, /15.45 mm/);
  assert.match($("dialogBody").textContent, /9.99 mm/);
  assert.match($("dialogBody").textContent, /24 point samples/);
  $("repeat-time").value = "44";
  $("repeat-time").oninput();
  const repeatAt44 = scene.ref;
  assert(repeatAt44 !== null);
  hit("dialogBody", "Both replaced");
  assert.deepEqual(scene.ref, repeatAt44);
  hit("dialogBody", "Largest miss");
  assert(+$("repeat-time").value >= 2);
  hit("dialogBody", "Save measured replay");
  assert.equal(files.at(-1)[0], "measured-replay.json");
  hit("dialogBody", "Save private comparison");
  assert.equal(files.at(-1)[0], "repeat.private.json");
  $("modal").close();
  $("modal").onclose?.();
  hit("inspect", "Compare a repeat");
  check();
  const demo = JSON.parse(fs.readFileSync("web/example.json"));
  const repeatFile = {
    format: "realityforge.capture/1",
    label: "Simulated follow-up",
    units: "m",
    up: "z",
    source: { kind: "simulation" },
    grips: [0, 1, 9, 10],
    chains: demo.trial.chains,
    dt: demo.trial.dt,
    xyz: demo.observation,
  };
  const readRepeat = (doc) =>
    $("repeat-file").onchange({
      target: { files: [{ size: 1, text: async () => JSON.stringify(doc) }] },
    });
  await readRepeat({ ...repeatFile, dt: 0.02 });
  assert.match($("dialogBody").textContent, /clock/);
  await readRepeat(repeatFile);
  assert.match($("dialogBody").textContent, /Mean free-point error/);
  $("modal").close();
  $("modal").onclose?.();
  check();
  tab("model");
  $("export").click();
  hit("dialogBody", "Portable simulator");
  assert.equal(files.at(-1)[0], "model.json");
  check();
  tab("plan");
  $("point").onchange({ target: { value: "5" } });
  $("optimize").click();
  check();
  hit("advice", "Compare two readings");
  check();
  assert.match($("offset-summary").textContent, /Two moves reduce ambiguity/);
  assert.match($("offset-summary").textContent, /best single 7.39 mm/);
  assert.match($("offset-summary").textContent, /best pair 5.27 mm/);
  assert.match($("offset-summary").textContent, /Pull · 1.610 s/);
  hit("offset-summary", "Simulate both readings");
  check();
  assert.match($("offset-answer").textContent, /2 of 4 models remain/);
  assert.match($("offset-answer").textContent, /Move left/);
  hit("offset-summary", "Save paired test");
  assert.equal(files.at(-1)[0], "paired-test.json");
  $("offset-z0").value = "999";
  $("offset-z0").oninput();
  assert.doesNotMatch($("offset-answer").textContent, /Move left/);
  hit("offset-summary", "Check the two readings");
  assert.match($("offset-answer").textContent, /No compatible model/);
  assert.doesNotMatch($("offset-answer").textContent, /Preview selected move/);
  $("offset-width").value = "80";
  $("offset-width").oninput();
  assert.match($("offset-summary").textContent, /No smaller/);
  assert.match($("offset-answer").textContent, /No response applied/);
  $("offset-bias").value = "-1";
  $("offset-bias").oninput();
  assert.doesNotMatch($("offset-summary").textContent, /Save paired test/);
  $("modal").close();
  $("modal").onclose?.();
  hit("advice", "Is a reading worth it?");
  check();
  assert.match($("probe-score").textContent, /Test before moving/);
  assert.match($("probe-score").textContent, /1.421 mm/);
  hit("probe-score", "Try simulated");
  assert.match($("probe-score").textContent, /Simulated example/);
  $("probe-reading").value = "30000";
  $("probe-reading").oninput();
  assert.doesNotMatch($("probe-score").textContent, /Preview chosen/);
  hit("probe-score", "Check reading");
  assert.match($("probe-score").textContent, /Withhold/);
  $("probe-price").value = "1";
  $("probe-price").oninput();
  assert.match($("probe-score").textContent, /Skip the test/);
  assert.doesNotMatch($("probe-score").textContent, /Withhold/);
  $("probe-price").value = "";
  $("probe-price").oninput();
  assert.doesNotMatch($("probe-score").textContent, /Save comparison/);
  $("probe-price").value = "0";
  $("probe-price").oninput();
  hit("probe-score", "Try simulated");
  hit("probe-score", "Save comparison");
  assert.equal(files.at(-1)[0], "instrument.json");
  hit("probe-score", "Preview chosen move");
  check();
  assert.equal($("program").value, "reset");
  assert.equal(+$("scrub").value, 320);
  $("undo").click();
  assert.equal($("program").value, "record");
  tab("model");
  await load("hidden support", /./);
  assert(!$("fixtureControls").hidden);
  $("tryShelf").click();
  check();
  const report = () => $("challenge-result").textContent;
  assert.match(report(), /72.78 mm/);
  assert.match(report(), /Outside every original model/);
  assert.match(report(), /With plane · M1, M2, M4/);
  assert.match(report(), /Check a different move/);
  const after = scene.pose;
  $("follow-frame").value = "1";
  $("follow-frame").oninput();
  assert.notDeepEqual(scene.pose, after);
  hit("challenge-result", "Return to test frame");
  assert.deepEqual(scene.pose, after);
  hit("challenge-result", "Save compatible 3D world");
  assert.equal(files.at(-1)[0], "surviving-world.json");
  hit("challenge-result", "Save support check");
  assert.equal(files.at(-1)[0], "support-check.json");
  hit("challenge-result", "Simulate this repeat");
  check();
  assert.match(report(), /compatible across both/);
  hit("follow-result", "Save both checks");
  assert.equal(files.at(-1)[0], "both-checks.json");
  hit("follow-result", "Save world after");
  assert.equal(files.at(-1)[0], "rechecked-world.json");
  $("modal").close();
  $("modal").onclose?.();
  tab("plan");
  $("point").onchange({ target: { value: "6" } });
  $("optimize").click();
  hit("advice", "Test a missing support");
  check();
  assert.equal(report(), "");
  hit("dialogBody", "Try a hidden shelf");
  check();
  assert.match(report(), /231.00 mm/);
  const enter = (k, v) => {
    $(k).value = String(v);
    $(k).oninput();
  };
  enter("challenge-y", "77.87");
  assert.equal(report(), "");
  enter("challenge-z", "-2.77");
  enter("challenge-plane", "231");
  hit("dialogBody", "Check entered changes");
  check();
  assert.doesNotMatch(report(), /Synthetic follow-up/);
  assert.match(report(), /Check independent repeat/);
  enter("follow-y", "2000");
  enter("follow-z", "2000");
  hit("challenge-result", "Check independent repeat");
  assert.match(report(), /No common explanation/);
  assert.doesNotMatch(report(), /world after both/);
  enter("follow-y", "0");
  assert.equal($("follow-result").textContent, "");
  enter("challenge-y", 9000);
  hit("dialogBody", "Check entered changes");
  assert.match(report(), /No listed explanation/);
  assert.doesNotMatch(report(), /Save compatible/);
  enter("challenge-plane", 800);
  hit("dialogBody", "Check entered changes");
  assert.match(report(), /conflicts/);
  assert.doesNotMatch(report(), /Save support check/);
  $("modal").close();
  $("modal").onclose?.();
  tab("model");
  await load("tracking point", /fork/);
  assert.equal($("member").value, "saved_open");
  const baseline = $("mean").textContent;
  hit("sitePanel", "With P");
  check();
  assert.equal($("member").value, "saved_sensor");
  assert.notEqual($("mean").textContent, baseline);
  tab("inspect");
  assert.match($("inspect").textContent, /Retrospective/);
  assert.doesNotMatch($("inspect").textContent, /Export camera plan/);
  $("export").click();
  hit("dialogBody", "Replayable observer");
  assert.equal(files.at(-1)[0], "observer.json");
  tab("model");
  $("s-bend").value = "1.3";
  $("s-bend").oninput();
  flush();
  $("s-bend").onchange();
  assert.equal($("member").value, "mean");
  assert(!$("undo").disabled);
  check();
  $("undo").click();
  assert.equal($("member").value, "saved_sensor");
  tab("action");
  $("s-z").value = "40";
  $("s-z").oninput();
  flush();
  $("s-z").onchange();
  assert.equal($("metricName").textContent, "Displacement");
  assert.equal($("member").value, "mean");
  check();
  await load("Cycle between markers", /reading per frame/i);
  assert.equal($("member").value, "scan");
  assert(scene.sample);
  const active = $("mean").textContent;
  $("rewind").click();
  assert(!scene.sample);
  $("scrub").oninput({ target: { value: "4" } });
  assert.match($("slotStatus").textContent, /10 ms delay/);
  tab("inspect");
  assert.match($("inspect").textContent, /Retrospective/);
  assert.doesNotMatch($("inspect").textContent, /Export camera plan/);
  tab("model");
  hit("sitePanel", "Grips only");
  assert.notEqual($("mean").textContent, active);
  assert(!scene.sample);
  hit("sitePanel", "Cycle");
  assert.equal($("mean").textContent, active);
  $("export").click();
  hit("dialogBody", "Sensor program");
  assert.equal(files.at(-1)[0], "program.json");
  $("export").click();
  hit("dialogBody", "sensor log");
  assert.equal(files.at(-1)[0], "stream.csv");
  $("s-bend").value = "1.3";
  $("s-bend").oninput();
  flush();
  $("s-bend").onchange();
  assert(!scene.sample);
  assert.equal($("member").value, "mean");
  $("undo").click();
  assert.equal($("member").value, "scan");
  assert(scene.sample);
  check();
  hit("sitePanel", "Try a sensor outage");
  check();
  assert.equal($("member").value, "scan");
  assert.match($("sitePanel").textContent, /79 missing/);
  assert.match($("slotStatus").textContent, /grips only/);
  assert.match($("callout").textContent, /Grips only/);
  assert(!scene.sample);
  assert.notEqual($("mean").textContent, active);
  $("scrub").oninput({ target: { value: "3" } });
  assert(scene.sample);
  assert.match($("slotStatus").textContent, /frame 2/);
  $("export").click();
  hit("dialogBody", "Timed sensor log");
  assert.equal(files.at(-1)[0], "arrivals.csv");
  hit("sitePanel", "Longest grip-only interval");
  assert(!scene.sample);
  hit("sitePanel", "Restore full sensor log");
  check();
  assert(scene.sample);
  assert.equal($("mean").textContent, active);
  const scanSource = JSON.parse(Buffer.from(packed["scan.json"], "base64"));
  const program = JSON.stringify(F.scanProgram(scanSource));
  const log = F.scanCSV(scanSource, true);
  await $("file").onchange({
    target: {
      value: "program.json",
      files: [
        {
          name: "program.json",
          size: program.length,
          text: async () => program,
        },
      ],
    },
  });
  assert.equal($("member").value, "hybrid");
  assert(!scene.ref);
  assert.match($("sitePanel").textContent, /Attach sensor log/);
  await $("scanLog").onchange({
    target: {
      value: "stream.csv",
      files: [{ name: "stream.csv", size: log.length, text: async () => log }],
    },
  });
  check();
  assert.equal($("member").value, "scan");
  assert(!scene.ref && scene.sample);
  assert.match($("comparison").textContent, /No independent error/);
  assert.match($("sitePanel").textContent, /Replace sensor log/);
  const arrivals = F.arrivalCSV(F.outage(scanSource));
  await $("scanLog").onchange({
    target: {
      value: "arrivals.csv",
      files: [
        {
          name: "arrivals.csv",
          size: arrivals.length,
          text: async () => arrivals,
        },
      ],
    },
  });
  check();
  assert.equal($("member").value, "scan");
  assert(!scene.ref);
  assert.match($("sitePanel").textContent, /Timed sensor log/);
  assert.match($("sitePanel").textContent, /79 missing/);
  assert.match($("comparison").textContent, /No independent error/);
  hit("sitePanel", "Longest grip-only interval");
  assert.match($("slotStatus").textContent, /grips only/);
  hit("sitePanel", "Grips only");
  assert.equal($("member").value, "hybrid");
  hit("sitePanel", "Cycle");
  assert.equal($("member").value, "scan");
  await $("scanLog").onchange({
    target: {
      value: "strict.csv",
      files: [{ name: "strict.csv", size: log.length, text: async () => log }],
    },
  });
  assert.doesNotMatch($("sitePanel").textContent, /79 missing/);
  assert(scene.sample);
  check();
  await load("Reach a target shape", /reconstructed shape/i);
  tab("plan");
  assert.equal($("metricName").textContent, "To goal");
  assert.equal($("reach").hidden, false);
  assert.match($("comparison").textContent, /static target/);
  assert.match($("reachLimits").textContent, /Best static fit/);
  const target = scene.ref,
    initial = $("mean").textContent;
  $("step").click();
  assert.deepEqual(scene.ref, target);
  $("relaxed").checked = true;
  $("relaxed").onchange();
  assert.equal(scene.relaxed.length, target.length);
  $("proof").click();
  assert.equal(files.at(-1)[0], "geometry-check.json");
  $("reachCap").value = "501";
  $("reachCap").oninput();
  assert($("reachCompare").disabled && $("proof").disabled && !scene.relaxed);
  $("reachCap").value = "40";
  $("reachCap").oninput();
  assert(!$("reachCompare").disabled && !$("proof").disabled && scene.relaxed);
  $("reachCompare").click();
  for (let i = 0; i < 200 && $("reachCompare").disabled; i++) {
    await new Promise(setImmediate);
    flush();
  }
  check();
  assert.match($("reachList").textContent, /Direct/);
  hit("reachList", "Best tested");
  assert.equal($("program").value, "shape");
  assert.notEqual($("mean").textContent, initial);
  assert.equal(+$("scrub").value, 90);
  assert.deepEqual(scene.ref, target);
  $("undo").click();
  assert.equal($("program").value, "record");
  assert.equal($("mean").textContent, initial);
  check();
  await load("Change a harness grip", /missing marker/i);
  assert.equal($("member").value, "distributed");
  assert($("pin").hidden && $("release").disabled && !$("posePanel").hidden);
  assert($("environmentSection").hidden);
  assert(scene.pose && scene.ref && scene.ensemble.length === 3);
  assert.match($("comparison").textContent, /short tail/);
  const beamInitial = scene.pose,
    baseText = $("mean").textContent;
  $("hiddenChoice").onchange({ target: { value: "1" } });
  check();
  assert.notDeepEqual(scene.pose, beamInitial);
  $("undo").click();
  $("showScalar").click();
  check();
  assert.match($("scalarResult").textContent, /One input/);
  assert.notDeepEqual(scene.pose, beamInitial);
  $("clearScalar").click();
  assert.equal($("mean").textContent, baseText);
  $("member").onchange({ target: { value: "translate" } });
  check();
  assert($("beamRoll").hidden);
  assert.notDeepEqual(scene.pose, beamInitial);
  $("reset").click();
  for (const [name, value] of [
    ["s-stretch", "120"],
    ["s-socket", "22"],
    ["s-rollLeft", "11"],
    ["s-length", "1.04"],
  ]) {
    const prev = scene.pose;
    $(name).value = value;
    $(name).oninput();
    flush();
    $(name).onchange();
    check();
    assert.notDeepEqual(prev, scene.pose);
  }
  $("reset").click();
  tab("inspect");
  hit("inspect", "Design a measurement");
  check();
  assert.match($("inspect").textContent, /With one bit/);
  hit("inspect", "Read the simulated bit");
  assert.match($("inspect").textContent, /extra distance/);
  hit("inspect", "Export both decisions");
  assert.equal(files.at(-1)[0], "camera-roll.json");
  tab("plan");
  $("optimize").click();
  check();
  assert.match($("advice").textContent, /21 grip/);
  hit("advice", "Try (");
  check();
  assert.equal($("metricName").textContent, "Displacement");
  $("export").click();
  hit("dialogBody", "Portable simulator");
  assert.equal(files.at(-1)[0], "loaded.json");
  $("reset").click();
  check();
  await load("Reset to the synthetic", /harness/i);
  assert($("sitePanel").hidden);
  for (const name of process.argv.slice(2)) {
    const data = fs.readFileSync(name, "utf8");
    await $("file").onchange({
      target: {
        value: name,
        files: [{ size: data.length, name, text: async () => data }],
      },
    });
    check();
    if (name.endsWith(".csv")) {
      assert.match($("dialogTitle").textContent, /Reconstruct cable/);
      hit("dialogBody", "Open reconstruction");
      assert(!$("modal").open, $("dialogBody").textContent);
    } else {
      const d = JSON.parse(data);
      assert.equal($("name").textContent, d.label);
      if (d.shape_goal) {
        tab("plan");
        assert.deepEqual(scene.ref, d.shape_goal);
        assert.equal($("metricName").textContent, "To goal");
        assert.match($("comparison").textContent, /Simulation only/);
        assert.match($("reachCurrent").textContent, /Peak stretch/);
        if (d.shape_search.checks.start_clearance_mm < 0)
          assert.match(
            $("reachCurrent").textContent,
            /below the orientation plane/,
          );
      }
      if (d.monitor) assert.equal($("member").value, "saved_open");
      if (d.scan && d.observation) {
        assert.equal($("member").value, "scan");
        assert(scene.sample);
      } else if (F.isBeam(d)) {
        assert.equal($("member").value, d.config.transport);
        assert($("pin").hidden);
      } else if (d.world.correction || d.world.drift)
        assert.equal($("member").value, "hybrid");
    }
    if (name.endsWith(".csv")) assert(scene.ref);
    else {
      const original = JSON.parse(data);
      assert.deepEqual(
        scene.ref,
        original.observation?.[Number($("scrub").value)] ?? original.shape_goal,
      );
      if (!original.observation && !original.shape_goal) {
        assert.equal($("metricName").textContent, "Displacement");
        assert.match($("comparison").textContent, /Forecast only/);
      }
    }
    check();
  }
  console.log("Editor bindings passed. Input files:", process.argv.length - 2);
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
