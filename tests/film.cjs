// Optional round trip through compressed MP4. Requires @napi-rs/canvas,
// Node and FFmpeg with an MPEG-4 encoder. Writes only under work/.
"use strict";
const assert = require("node:assert/strict"),
  fs = require("node:fs"),
  path = require("node:path"),
  { spawn } = require("node:child_process"),
  canvas = require("@napi-rs/canvas");
require("../web/table/example.js");
require("../web/table/core.js");
require("../web/table/reader.js");
require("../web/table/capture.js");
const V = RF_VIDEO,
  K = RF_TABLE;
const w = 768,
  h = 436,
  count = 48;
const work = path.resolve("work"),
  dest = path.resolve(process.argv[2] || "work/practice-video");
const args = [
  "-nostdin",
  "-v",
  "error",
  "-threads",
  "1",
  "-filter_threads",
  "1",
];
function child(command) {
  const proc = spawn(process.env.FFMPEG || "ffmpeg", [...args, ...command], {
    stdio: ["pipe", "pipe", "inherit"],
  });
  const done = new Promise((resolve, reject) => {
    proc.on("error", reject);
    proc.on("close", (code) =>
      code ? reject(new Error("Video codec exited " + code)) : resolve(),
    );
  });
  return { proc, done };
}
async function test() {
  assert(dest.startsWith(work + path.sep) && !fs.existsSync(dest));
  fs.mkdirSync(dest, { recursive: true });
  assert(fs.realpathSync(dest).startsWith(fs.realpathSync(work) + path.sep));
  const source = path.join(dest, "practice.mp4");
  const stage = canvas.createCanvas(w, h),
    ctx = stage.getContext("2d");
  const encode = child([
    "-f",
    "rawvideo",
    "-pixel_format",
    "rgba",
    "-video_size",
    w + "x" + h,
    "-r",
    "4",
    "-i",
    "pipe:0",
    "-an",
    "-c:v",
    "mpeg4",
    "-q:v",
    "3",
    "-pixel_format",
    "yuv420p",
    "-threads",
    "1",
    source,
  ]);
  for (let i = 0; i < count; i++) {
    V.demo(ctx, i);
    if (
      !encode.proc.stdin.write(Buffer.from(ctx.getImageData(0, 0, w, h).data))
    )
      await new Promise((resolve) => encode.proc.stdin.once("drain", resolve));
  }
  encode.proc.stdin.end();
  await encode.done;
  const decode = child([
    "-i",
    source,
    "-map",
    "0:v:0",
    "-an",
    "-pix_fmt",
    "rgba",
    "-f",
    "rawvideo",
    "-threads",
    "1",
    "pipe:1",
  ]);
  decode.proc.stdin.end();
  let tick = 0,
    offset = 0,
    initial;
  const data = new Uint8ClampedArray(w * h * 4),
    api = V.instruments(),
    reader = V.reader(api, w, h);
  for await (const chunk of decode.proc.stdout) {
    let start = 0;
    while (start < chunk.length) {
      const n = Math.min(data.length - offset, chunk.length - start);
      data.set(chunk.subarray(start, start + n), offset);
      offset += n;
      start += n;
      if (offset === data.length) {
        reader.accept(data, reader.measure(data));
        if (!tick) initial = new canvas.ImageData(data.slice(), w, h);
        tick++;
        offset = 0;
      }
    }
  }
  await decode.done;
  assert.equal(tick, count);
  assert.equal(offset, 0);
  const route = reader.route();
  V.preview(ctx, initial, route);
  fs.writeFileSync(path.join(dest, "trace.png"), stage.toBuffer("image/png"));
  const solve = K.engine(Buffer.from(RF_PLANAR_WASM, "base64"));
  const doc = V.build(reader, route, 544, solve, { fit: true, example: true });
  let worst = 0;
  reader.ends.forEach(([a, b], i) => {
    const phase = (Math.max(0, i - 1) * Math.PI) / 20;
    for (const [p, q] of [
      [a, [112 + 22 * Math.sin(0.8 * phase), 220 + 30 * Math.sin(phase)]],
      [b, [656 - 50 * (1 - Math.cos(phase)), 220 + 63 * Math.sin(0.8 * phase)]],
    ])
      worst = Math.max(worst, K.dist(p, q));
  });
  assert(worst < 2, "maximum tag discrepancy " + worst);
  assert(route.main.support > 0.6, "low contrast practice image");
  fs.writeFileSync(path.join(dest, "session.json"), JSON.stringify(doc));
  fs.writeFileSync(
    path.join(dest, "program.planar.json"),
    JSON.stringify(doc.program),
  );
  fs.writeFileSync(
    path.join(dest, "wasm.csv"),
    K.csv(solve(doc.program).output),
  );
  console.log(
    tick,
    "MP4 frames read, maximum tag discrepancy",
    worst.toFixed(2),
    "px, model",
    doc.identification.ranked[0].law.law,
  );
}
test().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
