// Unit test the scene renderer on an offscreen drawing surface, without a browser.
// Optional dependency @napi-rs/canvas. Only synthetic data goes into the public preview.
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
const { createCanvas, GlobalFonts } = require("@napi-rs/canvas");
const F = require("../web/kernel.js");
require("../web/reach.js");
require("../web/scan.js");
require("../web/beam.js");
require("../web/experiment.js");
global.window = { Forge: F, devicePixelRatio: 1 };
global.ResizeObserver = class {
  observe() {}
};
require("../web/view.js");
GlobalFonts.registerFromPath(
  "web/fonts/IBMPlexMono-Regular.woff2",
  "IBM Plex Mono",
);
async function main() {
  await F.init(
    ...["solver", "decision"].map((id) =>
      fs.readFileSync("web/" + id + ".wasm"),
    ),
  );
  await F.initBeam(fs.readFileSync("web/beam.wasm"));
  const doc = F.validate(
    JSON.parse(fs.readFileSync(process.argv[2] || "web/example.json")),
  );
  const { trial: t } = doc,
    dir = process.argv[3] || "work/view";
  fs.mkdirSync(dir, { recursive: true });
  const r = F.replay(doc);
  const xyz =
    doc.scan && doc.observation
      ? F.scanEstimate(
          t,
          doc.scan,
          doc.world.rest,
          r.hybrid,
          F.scanPackets(doc),
        )
      : doc.monitor?.assisted || r.hybrid || r.mean;
  const driven = t.driver[1].flatMap((a, i) => (a[0] ? [i] : []));
  const frame = Math.floor(0.42 * xyz.length);
  const show = {
    pred: true,
    ref: true,
    ensemble: F.isBeam(doc),
    grid: true,
    clamps: true,
    diff: false,
    nodes: true,
  };
  const proof = doc.shape_goal
    ? F.shapeCertificate(doc, doc.shape_search.virtual_radius_m)
    : null;
  const relaxed = proof
    ? [
        ...t.start[1].slice(0, 2),
        ...proof.witness_m,
        ...t.start[1].slice(-2).map((v) => F.add(v, proof.upper_shift_m)),
      ]
    : null;
  const selected =
    t.chains.length > 1 ? t.chains.at(F.isBeam(doc) ? -1 : 1).at(-1) : 5;
  for (const [w, h] of [
    [880, 570],
    [680, 440],
    [376, 322],
  ]) {
    const canvas = createCanvas(w, h);
    Object.assign(canvas, {
      clientWidth: w,
      clientHeight: h,
      addEventListener() {},
      style: {},
    });
    const view = new F.RigView(canvas, () => {});
    view.fit(t, xyz, doc.shape_goal);
    view.scene = {
      pose: xyz[frame],
      sample:
        doc.scan && doc.observation ? F.scanPackets(doc)[frame - 3] : null,
      inferredTube: doc.source?.kind === "depth",
      relaxed,
      ref: doc.observation?.[frame] ?? doc.shape_goal,
      links: F.edges(t.chains),
      edges: F.edges(t.chains),
      driven,
      selected,
      floor: -1000,
      ball: [0, 0, 0, 0],
      radius: F.isBeam(doc) ? 0.004 : doc.world.members[0].model.settings[6],
      bits: null,
      count: t.start[0].length,
      show,
      trail: null,
      edit: false,
      ensemble: r.runs.map((z) => z.xyz[frame]),
      inferredPoint: doc.completion?.index,
      arcs:
        F.isBeam(doc) && r.runs.length > 1
          ? F.rollArcs(t, xyz[frame], doc.half_angle_deg)
          : null,
      target: null,
    };
    for (const mode of ["3d", "front", "top"]) {
      view.home(mode);
      view.draw();
      assert.equal(view.points.length, t.start[0].length);
      assert(view.points.every((p) => p.every(Number.isFinite)));
      const image = canvas.toBuffer("image/png");
      fs.writeFileSync(path.join(dir, mode + "-" + w + ".png"), image);
      let misses = 0;
      for (const p of doc.shape_goal ? [...xyz, doc.shape_goal] : xyz)
        for (const v of p) {
          const q = view.px(v);
          if (q[0] < 0 || q[0] > w || q[1] < 0 || q[1] > h) misses++;
        }
      console.log(w, mode, "out of frame", misses);
      assert.equal(misses, 0);
    }
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
