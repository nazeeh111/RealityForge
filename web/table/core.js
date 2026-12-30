// Offline 4 Hz simulator and capture interface. The native calculation
// receives just a program. Measurements are used only by the comparison.
(function (root) {
  "use strict";
  const K = { rulerLimit: 120 };
  const types = ["viscous", "slide", "slider"];
  const fields = [
    "stretch",
    "hub",
    "plug",
    "drag",
    "rounding",
    "memory",
    "hold",
    "step",
  ];
  const sum = (x) => x.reduce((a, b) => a + b, 0);
  const mean = (x) => sum(x) / x.length;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const pair = (p) =>
    Array.isArray(p) &&
    p.length === 2 &&
    p.every((x) => Number.isFinite(x) && Math.abs(x) < 100);
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  const plus = (p, d, r = 1) => [p[0] + r * d[0], p[1] + r * d[1]];
  const diff = (p, q) => [p[0] - q[0], p[1] - q[1]];
  const lerp = (a, b, s) => plus(a, diff(b, a), s);
  const check = (ok, why) => {
    if (!ok) throw new Error(why);
  };
  const clone = (a) => JSON.parse(JSON.stringify(a));
  const list = (x, n, f) => Array.isArray(x) && x.length === n && x.every(f);
  const matrix = (x, n = 4) => list(x, n, (w) => list(w, 16, pair));
  const label = {
    fitted: "Opening fit · after 3 s",
    weighted: "Weighted alternatives",
    measured: "One additional reading",
    live: "Editable rod",
    paired: "Archived correction",
    joint: "One-image reconstruction",
    scan: "Cycled strip sensor",
    recovery: "Image + strip sensor",
    selected: "One extra start point",
    grips: "Fixture positions only",
    springs: "Spring replay",
  };
  function law(v) {
    check(
      v &&
        types.includes(v.law) &&
        fields.every((k) => Number.isFinite(v[k]) && Math.abs(v[k]) < 1e8) &&
        v.stretch > 0 &&
        v.hub >= 0 &&
        v.plug >= 0 &&
        v.drag >= 0 &&
        v.rounding > 0 &&
        v.step > 0 &&
        v.step <= 1.5 &&
        v.hold >= 0 &&
        v.hold <= 1 &&
        v.memory >= 0 &&
        v.memory <= 1.5 &&
        Number.isInteger(v.iterations) &&
        v.iterations >= 0 &&
        v.iterations <= 60,
      "Unsupported material settings.",
    );
    check(
      Object.keys(v).sort().join(",") ===
        [...fields, "law", "iterations"].sort().join(","),
      "Unexpected control in material.",
    );
  }
  function validate(p) {
    const fork = p?.format === "rf-planar/2";
    check(
      p &&
        (fork || p.format === "rf-planar/1") &&
        p.dt === 0.25 &&
        Object.keys(p).sort().join(",") ===
          (fork ? "branch," : "") + "dt,ends,format,law,start,turns",
      "Open a planar simulation model exported from this table.",
    );
    law(p.law);
    const n = p.ends?.length,
      leads = p.start?.[0]?.length;
    check(
      n >= 3 &&
        n <= 3000 &&
        [1, 4].includes(leads) &&
        list(p.start, 2, (x) => matrix(x, leads)) &&
        list(p.ends, n, (m) => list(m, leads, (c) => list(c, 2, pair))) &&
        list(p.turns, n, (m) => list(m, leads, pair)),
      "Expected two poses and a complete 4 Hz fixture path.",
    );
    if (fork)
      check(
        p.law.iterations > 0 &&
          list(p.branch, leads, (n) => [-1, 0, 1].includes(n)),
        "Each lead needs a valid branch and a positive iteration budget.",
      );
    for (let i = 0; i < leads; i++) {
      for (const t of [0, 1]) {
        const lead = p.start[t][i];
        check(
          dist(lead[0], p.ends[t][i][0]) < 1e-10 &&
            dist(lead[15], p.ends[t][i][1]) < 1e-10,
          "Start and driver positions do not match.",
        );
      }
      check(
        p.turns[1][i].every((a) => Math.abs(a) < 1e-10),
        "Measure turns relative to the second sample.",
      );
      for (let j = 0; j < 15; j++) {
        const d = dist(p.start[1][i][j], p.start[1][i][j + 1]);
        check(
          d >= 0.001 && d <= 3,
          "Geometry has a collapsed or oversized edge. Undo the last shape change.",
        );
      }
    }
    return p;
  }
  function session(x) {
    if (x?.format === "rf-planar/1" || x?.format === "rf-planar/2")
      x = {
        format: "rf-planar-session/1",
        kind: "program",
        title: "Imported program",
        program: x,
        turn_source: "provided",
        paths: {},
        trace: {},
        observations: null,
      };
    check(
      x?.format === "rf-planar-session/1" &&
        typeof x.title === "string" &&
        typeof x.turn_source === "string" &&
        [
          "program",
          "recorded",
          "capture",
          "development",
          "synthetic",
          "camera",
          "clip",
        ].includes(x.kind),
      "Choose a cable-table program or session.",
    );
    const p = validate(x.program),
      n = p.ends.length,
      leads = p.start[0].length;
    if (x.kind === "clip") {
      const meta = x.capture;
      check(
        leads === 1 &&
          n >= 4 &&
          n <= 240 &&
          x.plane &&
          x.fixture &&
          !x.observations &&
          !x.hypotheses &&
          meta &&
          ["user", "example"].includes(meta.source) &&
          [undefined, "tags", "features"].includes(meta.mode) &&
          Number.isFinite(meta.mm) &&
          meta.mm >= 30 &&
          meta.mm <= 5000 &&
          Number.isFinite(meta.ppm) &&
          meta.ppm > 0 &&
          Number.isFinite(meta.difference_mm) &&
          meta.difference_mm >= 0 &&
          typeof meta.light === "boolean" &&
          [true, false, undefined].includes(meta.ridge) &&
          Number.isFinite(meta.support) &&
          meta.support >= 0 &&
          meta.support <= 1.00001 &&
          list(meta.notes, n, (v) =>
            list(v, 2, (q) =>
              [
                "",
                "clicked",
                "initial point",
                "weak match",
                "second color match",
                "size changed",
                "large step",
              ].includes(q),
            ),
          ) &&
          Math.abs(1000 * dist(...p.ends[0][0]) - meta.mm) < 1e-6 &&
          p.turns.every((row) => row[0].every((x) => x === 0)),
        "Invalid tagged camera session.",
      );
      if (x.identification) {
        const { through, ranked } = x.identification;
        check(
          n >= 17 &&
            through === 12 &&
            x.paths?.fitted &&
            list(
              ranked,
              24,
              (r) =>
                r &&
                Number.isFinite(r.loss) &&
                r.loss >= 0 &&
                r.loss <= 14.000001 &&
                Number.isFinite(r.weight) &&
                r.weight > 0 &&
                r.weight <= 1,
            ) &&
            Math.abs(sum(ranked.map((r) => r.weight)) - 1) < 1e-7,
          "Check calibration interval and model weights.",
        );
        ranked.forEach((r) => law(r.law));
      } else check(!x.paths?.fitted, "Missing calibration history.");
    } else
      check(
        !x.paths?.fitted && !x.identification,
        "Fitting requires a tagged clip.",
      );
    if (x.inspection != null || x.paths?.measured || x.paths?.weighted) {
      const r = x.inspection;
      check(
        x.kind === "clip" &&
          x.identification &&
          r &&
          x.paths?.weighted &&
          x.paths?.measured &&
          [4, 8, 11].includes(r.node) &&
          Number.isInteger(r.tick) &&
          r.tick > 12 &&
          r.tick < n - 1 &&
          Number.isFinite(r.mm) &&
          Math.abs(r.mm) <= K.rulerLimit &&
          pair(r.center) &&
          pair(r.normal) &&
          Math.abs(Math.hypot(...r.normal) - 1) < 1e-6 &&
          ["click", "entered"].includes(r.origin) &&
          typeof r.incompatible === "boolean" &&
          list(r.weights, 24, (v) => Number.isFinite(v) && v >= 0) &&
          Math.abs(sum(r.weights) - 1) < 1e-7 &&
          Number.isFinite(r.nearest) &&
          r.nearest >= 0 &&
          Number.isFinite(r.sigma) &&
          r.sigma >= 4 &&
          Number.isFinite(r.effective) &&
          r.maximum &&
          Number.isInteger(r.maximum.tick) &&
          r.maximum.tick > r.tick &&
          r.maximum.tick < n &&
          Number.isInteger(r.maximum.node) &&
          r.maximum.node > 0 &&
          r.maximum.node < 15 &&
          Number.isFinite(r.maximum.mm) &&
          r.maximum.mm >= 0,
        "Invalid manual observation.",
      );
    }
    if (x.kind === "camera") {
      check(
        leads === 4 &&
          x.plane &&
          x.fixture &&
          list(x.warning, n, (r) => list(r, 5, (v) => typeof v === "boolean")),
        "Missing camera diagnostics.",
      );
      check(
        x.paths?.joint && x.paths.recovery && x.trace?.recovery,
        "Incomplete movie replay.",
      );
    }
    if (x.estimator != null)
      check(
        x.kind === "camera" && x.estimator === "moving-line/1",
        "Invalid projection method.",
      );
    if (x.alignment != null) {
      const a = x.alignment;
      check(
        x.kind === "camera" &&
          pair(a.before) &&
          pair(a.point) &&
          ["manual", "tracker"].includes(a.source) &&
          dist(p.ends[0][0][0], a.point) < 1e-8 &&
          (a.source !== "tracker" ||
            (pair(x.observations?.[0]?.[0]?.[0]) &&
              dist(x.observations[0][0][0], a.point) < 1e-8)),
        "The origin adjustment and initial hub disagree.",
      );
    }
    if (x.observations != null) {
      check(
        list(x.observations, n, (u) => matrix(u, leads)),
        "Wrong reference length or coordinates.",
      );
      // Only the video-only profile has an independently recovered set
      // of grips. Ordinary measured captures must share the exact driver.
      if (x.kind !== "camera")
        for (let t = 0; t < n; t++)
          for (let c = 0; c < leads; c++) {
            const curve = x.observations[t][c];
            check(
              dist(curve[0], p.ends[t][c][0]) < 1e-8 &&
                dist(curve[15], p.ends[t][c][1]) < 1e-8 &&
                (t >= 2 ||
                  curve.every((v, j) => dist(v, p.start[t][c][j]) < 1e-8)),
              "Reference has different start positions or drivers.",
            );
          }
    }
    check(
      x.paths &&
        x.trace &&
        typeof x.paths === "object" &&
        typeof x.trace === "object",
      "Missing replay metadata.",
    );
    for (const [k, y] of Object.entries(x.paths)) {
      check(
        k !== "live" &&
          Object.hasOwn(label, k) &&
          list(y, n, (v) => matrix(v, leads)),
        "Unsupported stored forecast.",
      );
      check(
        y.every((row, t) =>
          row.every(
            (curve, i) =>
              dist(curve[0], p.ends[t][i][0]) < 1e-7 &&
              dist(curve[15], p.ends[t][i][1]) < 1e-7,
          ),
        ),
        "Reference and predicted fixture positions differ.",
      );
    }
    if (x.inspection) {
      const k = x.inspection.incompatible ? n - 1 : x.inspection.tick;
      for (let i = 0; i <= k; i++)
        check(
          x.paths.measured[i][0].every(
            (pt, j) => dist(pt, x.paths.weighted[i][0][j]) < 1e-10,
          ),
          "A measurement must not rewrite history.",
        );
    }
    for (const [k, q] of Object.entries(x.trace)) {
      check(
        ["scan", "recovery"].includes(k) &&
          Object.hasOwn(x.paths, k) &&
          list(
            q,
            n,
            (r) =>
              r === null ||
              (r &&
                [4, 8, 11].includes(r.node) &&
                Number.isInteger(r.cable) &&
                r.cable >= 0 &&
                r.cable < leads &&
                pair(r.center) &&
                pair(r.normal) &&
                Math.abs(Math.hypot(...r.normal) - 1) < 1e-6 &&
                (r.mm === null ||
                  (Number.isFinite(r.mm) && Math.abs(r.mm) <= 48))),
          ),
        "Invalid strip readings.",
      );
    }
    const survey = x.kind === "clip" && x.capture.survey;
    if (survey) {
      check(
        [
          survey.width,
          survey.height,
          survey.sourceWidth,
          survey.sourceHeight,
        ].every((v) => Number.isFinite(v) && v > 0 && v <= 8000) &&
          [undefined, "lower-left"].includes(survey.origin) &&
          [survey.sourceWidth, survey.sourceHeight].every(
            (v) => Number.isInteger(v) && v >= 32 && v <= 1920,
          ) &&
          list(survey.corners, 4, (p) =>
            list(p, 2, (v) => Number.isFinite(v) && v >= 0 && v < 1920),
          ),
        "Invalid measured rectangle.",
      );
      const m = root.RF_VIDEO.survey(
        survey.corners,
        survey.sourceWidth,
        survey.sourceHeight,
        survey.width,
        survey.height,
        survey.origin === undefined,
      );
      check(Math.abs(m.ppm - x.capture.ppm) < 1e-6, "Unexpected board scale.");
      for (const a of [x.plane, x.fixture])
        check(
          list(a, 3, (q) => list(q, 3, Number.isFinite)) &&
            a.every((row, i) =>
              row.every((z, j) => Math.abs(z - m.plane[i][j]) < 1e-8),
            ),
          "Mismatched rectangle and projection.",
        );
    } else {
      for (const a of [x.plane, x.fixture])
        if (a != null)
          check(
            list(a, 6, (p) =>
              list(p, 2, (v) => Number.isFinite(v) && Math.abs(v) < 1e8),
            ),
            "Unsupported camera map.",
          );
      if (x.kind === "clip") {
        const { ppm } = x.capture;
        // Older session files encode both dimensions in the pixel-center
        // intercept. Require a single affine map for cable and grips.
        const w = x.capture.widthPx ?? Math.round(0.5 / x.plane[0][0]);
        const h = x.capture.heightPx ?? Math.round(0.5 / (1 - x.plane[0][1]));
        const expected = [
          [0.5 / w, 1 - 0.5 / h],
          [ppm / w, 0],
          [0, -ppm / h],
          [0, 0],
          [0, 0],
          [0, 0],
        ];
        check(
          [w, h].every((d) => Number.isInteger(d) && d >= 32 && d <= 1920) &&
            (x.capture.mm * ppm) / 1000 >= 1 &&
            p.ends.every(([pair]) =>
              pair.every(
                ([a, b]) =>
                  a * ppm >= -1e-6 &&
                  b * ppm >= -1e-6 &&
                  a * ppm < w &&
                  b * ppm < h,
              ),
            ) &&
            [x.plane, x.fixture].every((a) =>
              a.every((row, i) => row.every((v, j) => v === expected[i][j])),
            ),
          "Check pixel dimensions, affine projection and cable scale.",
        );
      }
    }
    if (x.kind === "clip" && x.identification) root.RF_VIDEO.checkFit(x);
    const h = x.hypotheses;
    if (h) {
      const N = h.weight?.length;
      check(
        N > 0 &&
          N <= 64 &&
          list(h.shapes, N, (v) => matrix(v, leads)) &&
          list(h.weight, N, (v) => Number.isFinite(v) && v > 0) &&
          Math.abs(sum(h.weight) - 1) < 1e-6,
        "Invalid geometric alternatives.",
      );
      check(
        pair(h.query) &&
          Number.isInteger(h.query[0]) &&
          h.query[0] >= 0 &&
          h.query[0] < leads &&
          Number.isInteger(h.query[1]) &&
          h.query[1] > 0 &&
          h.query[1] < 15,
        "Invalid suggested point.",
      );
      check(
        h.shapes.every((a) =>
          a.every(
            (v, i) =>
              dist(v[0], p.ends[0][i][0]) < 1e-8 &&
              dist(v[15], p.ends[0][i][1]) < 1e-8,
          ),
        ),
        "A proposed route misses a fixture.",
      );
    }
    return x;
  }
  function fit(h, value = null) {
    const [c, j] = h.query;
    check(value === null || pair(value), "Enter an XY position in metres.");
    const z = h.weight.map(
      (v, i) =>
        Math.log(Math.max(v, 1e-250)) -
        (value?.length
          ? 0.5 * (dist(h.shapes[i][c][j], value) / 0.005) ** 2
          : 0),
    );
    const top = Math.max(...z),
      prob = z.map((v) => Math.exp(v - top)),
      mass = sum(prob);
    const weights = prob.map((v) => v / mass);
    const shape = h.shapes[0].map((lead, c) =>
      lead.map((_, j) =>
        [0, 1].map((k) => sum(weights.map((w, i) => w * h.shapes[i][c][j][k]))),
      ),
    );
    return { shape, weights, effective: 1 / sum(weights.map((w) => w * w)) };
  }
  function seed(p, start) {
    return [0, 1].map((t) =>
      start.map((lead, c) =>
        lead.map((v, j) => {
          if (j === 0 || j === 15) return p.ends[t][c][j / 15].slice();
          const s = j / 15;
          return plus(
            v,
            diff(lerp(...p.ends[t][c], s), lerp(...p.ends[0][c], s)),
          );
        }),
      ),
    );
  }
  function displaced(p, opts = {}) {
    const {
      cable = p.start[0].length === 1 ? 0 : 1,
      handle = cable,
      shape = null,
      bow = 0,
      bends = null,
      dx = 0,
      dy = 0,
      yaw = 0,
      onset = 2,
      material = {},
    } = opts;
    check(
      [0, 1, 2, 3].includes(cable) &&
        [-1, 0, 1, 2, 3].includes(handle) &&
        handle < p.start[0].length &&
        cable < p.start[0].length &&
        [bow, dx, dy, yaw].every(Number.isFinite),
      "Check the selected fixtures.",
    );
    const out = clone(p);
    if (shape) out.start = seed(p, shape);
    out.law = { ...p.law, ...material };
    const inputs = bends ?? p.start[0].map((_, i) => (i === cable ? bow : 0));
    check(
      list(
        inputs,
        p.start[0].length,
        (x) => Number.isFinite(x) && Math.abs(x) <= 200,
      ),
      "Check the four bend offsets.",
    );
    for (const [id, offset] of inputs.entries())
      if (offset)
        for (const frame of out.start) {
          const wire = frame[id],
            d = diff(wire[15], wire[0]),
            r = Math.max(0.00001, Math.hypot(...d));
          for (let j = 1; j < 15; j++)
            wire[j] = plus(
              wire[j],
              [-d[1] / r, d[0] / r],
              0.001 * offset * Math.sin((Math.PI * j) / 15) ** 2,
            );
        }
    const begin = clamp(Math.floor(onset), 2, p.ends.length - 1);
    for (let t = begin; t < out.ends.length; t++) {
      const frac = Math.min(
          1,
          (t - begin + 1) / Math.min(8, out.ends.length - begin),
        ),
        s = frac ** 2 * (3 - 2 * frac);
      const i = handle === -1 ? 0 : 1;
      for (const c of handle === -1 ? p.start[0].map((_, i) => i) : [handle]) {
        out.ends[t][c][i] = plus(p.ends[t][c][i], [dx, dy], s * 0.001);
        out.turns[t][c][i] += (s * yaw * Math.PI) / 180;
      }
    }
    return validate(out);
  }
  function engine(raw) {
    let api;
    const remainder = (a, b) => {
      const r = a / b,
        u = Math.floor(r);
      return (
        a - b * (r - u < 0.5 || (r - u === 0.5 && u % 2 === 0) ? u : u + 1)
      );
    };
    const mem = () => new Uint8Array(api.memory.buffer);
    const imports = {
      math: { atan2: Math.atan2, cos: Math.cos, sin: Math.sin, remainder },
      mem: {
        memset: (p, v, n) => {
          mem().fill(v, p, p + n);
          return p;
        },
        memcpy: (p, q, n) => {
          mem().copyWithin(p, q, q + n);
          return p;
        },
      },
    };
    api = new WebAssembly.Instance(new WebAssembly.Module(raw), imports)
      .exports;
    return function run(p, side = p.branch) {
      validate(p);
      const n = p.ends.length,
        leads = p.start[0].length;
      let tail = Number(api.__heap_base.value);
      const alloc = (k) => {
        const ptr = tail;
        tail += k * 8;
        return ptr;
      };
      const initial = alloc(64 * leads),
        path = alloc(6 * leads * n),
        config = alloc(8 * leads),
        destination = alloc(32 * leads * n),
        stats = alloc(6 * leads * n),
        branches = side ? alloc(leads) : 0,
        diagnostics = side ? alloc(9 * leads * n) : 0;
      const pages = Math.ceil((tail - api.memory.buffer.byteLength) / 65536);
      if (pages > 0) api.memory.grow(pages);
      const numbers = (ptr, len) =>
        new Float64Array(api.memory.buffer, ptr, len);
      numbers(initial, 64 * leads).set(p.start.flat(3));
      const input = numbers(path, 6 * leads * n),
        control = numbers(config, 8 * leads);
      for (let i = 0; i < leads; i++) {
        control.set(
          fields.map((k) => p.law[k]),
          i * 8,
        );
        for (let t = 0; t < n; t++)
          input.set(
            [...p.ends[t][i][0], ...p.ends[t][i][1], ...p.turns[t][i]],
            (t * leads + i) * 6,
          );
      }
      if (side) {
        check(
          api.rf_buckle && list(side, leads, (s) => [-1, 0, 1].includes(s)),
          "Use the buckling module for this simulation.",
        );
        new Int32Array(api.memory.buffer, branches, leads).set(side);
      }
      const code = (side ? api.rf_buckle : api.rf_planar)(
        n,
        16,
        leads,
        p.law.iterations,
        types.indexOf(p.law.law),
        initial,
        path,
        config,
        destination,
        stats,
        branches,
        diagnostics,
      );
      check(
        code === 0,
        "The planar solve failed (" + code + "). Check lengths and material.",
      );
      const y = numbers(destination, n * 32 * leads);
      const output = Array.from({ length: n }, (_, t) =>
        Array.from({ length: leads }, (_, c) =>
          Array.from({ length: 16 }, (_, j) => {
            const i = ((t * leads + c) * 16 + j) * 2;
            return [y[i], y[i + 1]];
          }),
        ),
      );
      const report = side
        ? Array.from({ length: n }, (_, t) =>
            Array.from({ length: leads }, (_, c) =>
              Array.from(numbers(diagnostics + (t * leads + c) * 9 * 8, 9)),
            ),
          )
        : null;
      return { output, stats: numbers(stats, n * 6 * leads).slice(), report };
    };
  }
  function detail(q, a, b) {
    const d = diff(b, a),
      w = diff(q, a),
      f = clamp(
        (w[0] * d[0] + w[1] * d[1]) /
          Math.max(1e-16, d[0] * d[0] + d[1] * d[1]),
        0,
        1,
      );
    return lerp(a, b, f);
  }
  function segments(a, b, c, d) {
    const u = diff(b, a),
      v = diff(d, c),
      r = diff(c, a),
      cross = (p, q) => p[0] * q[1] - p[1] * q[0];
    const det = cross(u, v);
    if (det) {
      const h = cross(r, v) / det,
        k = cross(r, u) / det;
      if (h >= 0 && h <= 1 && k >= 0 && k <= 1) {
        const p = lerp(a, b, h);
        return [p, p, 0];
      }
    }
    const pairs = [
      [a, detail(a, c, d)],
      [b, detail(b, c, d)],
      [detail(c, a, b), c],
      [detail(d, a, b), d],
    ];
    let best = Infinity,
      ans;
    for (const pair of pairs) {
      const err = dist(...pair);
      if (err < best) {
        best = err;
        ans = [...pair, 1000 * err];
      }
    }
    return ans;
  }
  function gap(frame) {
    let mm = Infinity,
      closest;
    for (let i = 0; i < frame.length; i++)
      for (let j = frame.length === 1 ? 0 : i + 1; j < frame.length; j++)
        for (let a = 2; a < 13; a++)
          for (let b = i === j ? a + 4 : 2; b < 13; b++) {
            const p = frame[i][a],
              q = frame[i][a + 1],
              u = frame[j][b],
              v = frame[j][b + 1];
            const dx = Math.max(
              Math.min(p[0], q[0]) - Math.max(u[0], v[0]),
              Math.min(u[0], v[0]) - Math.max(p[0], q[0]),
              0,
            );
            const dy = Math.max(
              Math.min(p[1], q[1]) - Math.max(u[1], v[1]),
              Math.min(u[1], v[1]) - Math.max(p[1], q[1]),
              0,
            );
            if (dx * dx + dy * dy >= (mm / 1000) ** 2) continue;
            const [left, right, d] = segments(p, q, u, v);
            if (d < mm) {
              mm = d;
              closest = { left, right, i, j, a, b, mm };
              if (d === 0) return closest;
            }
          }
    return closest;
  }
  function assess(x, y) {
    const error = [],
      deform = [],
      pairs = [],
      byWire = [];
    let worst = 2,
      peak = 2,
      launch = null;
    const rest = x[1];
    for (let t = 0; t < x.length; t++) {
      const row = x[t],
        lengths = [];
      pairs.push(gap(row));
      if (t >= 2 && (launch === null || pairs[t].mm < pairs[launch].mm))
        launch = t;
      for (let c = 0; c < row.length; c++)
        for (let j = 0; j < 15; j++) {
          const orig = dist(rest[c][j], rest[c][j + 1]);
          lengths.push(
            Math.abs(dist(row[c][j], row[c][j + 1]) / Math.max(1e-8, orig) - 1),
          );
        }
      deform.push(Math.max(...lengths));
      if (t >= 2 && deform[t] > deform[peak]) peak = t;
      if (y) {
        byWire.push(
          row.map((line, c) =>
            mean(
              line.slice(1, 15).map((v, j) => 1000 * dist(v, y[t][c][j + 1])),
            ),
          ),
        );
        error.push(mean(byWire[t]));
        if (t >= 2 && error[t] > error[worst]) worst = t;
      }
    }
    return {
      error,
      byWire,
      deform,
      pairs,
      launch,
      worst,
      peak,
      mm: y ? mean(error.slice(2)) : null,
    };
  }
  function csv(path, turns = null) {
    const rows = ["tick,cable,node,x_m,y_m" + (turns ? ",turn_rad" : "")];
    path.forEach((row, i) =>
      row.forEach((wire, c) =>
        wire.forEach((v, j) =>
          rows.push(
            [
              i,
              c,
              j,
              ...v,
              ...(turns
                ? [j === 0 || j === 15 ? turns[i][c][j / 15] : ""]
                : []),
            ].join(","),
          ),
        ),
      ),
    );
    return rows.join("\n") + "\n";
  }
  function fromCSV(text) {
    const rows = text
        .trim()
        .replace(/^\uFEFF/, "")
        .split(/\r?\n/),
      header = rows.shift();
    const angular = header === "tick,cable,node,x_m,y_m,turn_rad";
    check(
      angular || header === "tick,cable,node,x_m,y_m",
      "Use the supplied CSV headings. All positions are metres.",
    );
    const x = [],
      q = [];
    let count = 0,
      last = 0;
    for (const row of rows) {
      const f = row.split(",").map((s) => s.trim()),
        [i, c, j] = f.slice(0, 3).map(Number);
      check(
        f.length === (angular ? 6 : 5) &&
          f.slice(0, 5).every((v) => v !== "" && Number.isFinite(Number(v))) &&
          Number.isInteger(i) &&
          i >= 0 &&
          i < 3000 &&
          Number.isInteger(j) &&
          j >= 0 &&
          j < 16 &&
          Number.isInteger(c) &&
          c >= 0 &&
          c < 4,
        "Check the tick, lead and point indices.",
      );
      x[i] ??= Array.from({ length: 4 }, () => Array(16).fill(null));
      q[i] ??= Array.from({ length: 4 }, () => [0, 0]);
      check(!x[i][c][j], "Two rows have the same address.");
      x[i][c][j] = [+f[3], +f[4]];
      check(pair(x[i][c][j]), "Position out of range.");
      if (angular) {
        if (j === 0 || j === 15) {
          check(
            f[5] !== "" && Number.isFinite(+f[5]),
            "Provide both turns at every tick.",
          );
          q[i][c][j / 15] = +f[5];
        } else check(f[5] === "", "Enter turns on fixture rows only.");
      }
      last = Math.max(last, i);
      count++;
    }
    const leads = x.some((row) => row?.slice(1).some((q) => q.some(Boolean)))
      ? 4
      : 1;
    if (leads === 1)
      for (let t = 0; t < x.length; t++)
        if (x[t]) {
          x[t].length = 1;
          q[t].length = 1;
        }
    const n = last + 1,
      full = count === n * leads * 16;
    check(
      n >= 3 &&
        (full || count === leads * (32 + 2 * (n - 2))) &&
        Array.from({ length: n }, (_, i) =>
          x[i]?.every((lead) => pair(lead[0]) && pair(lead[15])),
        ).every(Boolean) &&
        matrix(x[0], leads) &&
        matrix(x[1], leads),
      "Supply each fixture at every tick plus two complete starting shapes. Provide all or no later free points.",
    );
    const law = {
      stretch: 25,
      hub: 20,
      plug: 20,
      drag: 0.02,
      rounding: 0.04,
      memory: 1,
      hold: 1,
      step: 0.45,
      iterations: 8,
      law: "viscous",
    };
    return session({
      format: "rf-planar-session/1",
      kind: "capture",
      title: "Imported capture",
      paths: {},
      trace: {},
      observations: full ? x : null,
      turn_source: angular ? "provided in CSV" : "assumed zero",
      program: {
        format: "rf-planar/1",
        start: x.slice(0, 2),
        ends: x.map((z) => z.map((row) => [row[0], row[15]])),
        turns: q,
        law,
        dt: 0.25,
      },
    });
  }
  Object.assign(K, {
    label,
    types,
    clamp,
    dist,
    mean,
    sum,
    plus,
    diff,
    lerp,
    check,
    validate,
    session,
    fit,
    seed,
    displaced,
    engine,
    gap,
    segments,
    assess,
    csv,
    fromCSV,
  });
  root.RF_TABLE = K;
})(globalThis);
