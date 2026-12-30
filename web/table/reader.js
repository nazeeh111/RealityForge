// Local, bounded single-cable reader. No DOM or filesystem dependencies.
// At later ticks only two observed end tags leave the measurement stage.
(function (root) {
  "use strict";
  const K = root.RF_TABLE,
    { check, dist, mean, clamp } = K;
  const shots = [3, 6, 9, 12],
    through = 12;
  const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
  const bytes = (s) => Uint8Array.from(atob(s), (v) => v.charCodeAt(0));
  const engine = (s) =>
    new WebAssembly.Instance(new WebAssembly.Module(bytes(s)), {
      math: { exp: Math.exp },
    }).exports;

  // Pixel, queue, search and result memory never alias. All views are
  // constructed after growth, which can detach the previous buffer.
  function arena(api) {
    let tail = Number(api.__heap_base.value);
    return {
      take(n) {
        const p = Math.ceil(tail / 8) * 8;
        tail = p + n;
        return p;
      },
      finish() {
        const pages = Math.ceil((tail - api.memory.buffer.byteLength) / 65536);
        if (pages > 0) api.memory.grow(pages);
        return api.memory.buffer;
      },
    };
  }
  function instruments(eye = root.RF_EYE_WASM, trace = root.RF_TRACE_WASM) {
    const tags = engine(eye),
      wire = engine(trace);
    function pins(w, h, pixels, previous = null) {
      check(
        valid(w, h) && pixels.length === 4 * w * h,
        "Unexpected camera dimensions.",
      );
      check(!previous || isPath(previous, 2), "Invalid prior tag positions.");
      const a = arena(tags),
        image = a.take(4 * w * h),
        last = a.take(32),
        out = a.take(80),
        queue = a.take(w * h * 4),
        mask = a.take(w * h),
        buffer = a.finish();
      new Uint8Array(buffer, image, 4 * w * h).set(pixels);
      if (previous) new Float64Array(buffer, last, 4).set(previous.flat());
      const code = tags.rf_pair(
        w,
        h,
        image,
        last,
        previous ? 1 : 0,
        out,
        queue,
        mask,
      );
      check(code !== 1, "The tag reader rejected the frame.");
      const rows = range(2, (i) =>
        Array.from(new Float64Array(buffer, out + i * 40, 5)),
      );
      return {
        code,
        xy: rows.map((x) => x.slice(0, 2)),
        area: rows.map((x) => x[2]),
        rival: rows.map((x) => x[4]),
      };
    }
    function curve(
      w,
      h,
      gray,
      ends,
      {
        point = null,
        alternative = null,
        light = false,
        level = 165,
        radius = 0,
      } = {},
    ) {
      check(
        valid(w, h) &&
          gray.length === w * h &&
          isPath(ends, 2) &&
          (!point || isPath([point], 1)) &&
          (!alternative || isPath(alternative, 16)),
        "Check both end locations and the proposed route.",
      );
      const a = arena(wire),
        img = a.take(w * h),
        pins = a.take(32),
        coords = a.take(48),
        old = a.take(256),
        opt = a.take(32),
        out = a.take(280),
        temp = a.take(wire.rf_trace_bytes()),
        buffer = a.finish();
      new Uint8Array(buffer, img, w * h).set(gray);
      const write = (ptr, x) => new Float64Array(buffer, ptr, x.length).set(x);
      write(pins, ends.flat());
      write(coords, [...ends.flat(), ...(point || [0, 0])]);
      if (alternative) write(old, alternative.flat());
      write(opt, [1, level, radius, 0.23]);
      const r = wire.rf_trace(
        w,
        h,
        img,
        2,
        pins,
        coords,
        Number(light),
        +!!point,
        +!!alternative,
        old,
        opt,
        out,
        temp,
      );
      check(
        r === 0,
        "Cannot trace this route. Keep the tags apart and place the guide on the cable between them.",
      );
      const values = new Float64Array(buffer, out, 35);
      return {
        xy: range(16, (i) => Array.from(values.slice(2 * i, 2 * i + 2))),
        length: values[32],
        support: values[33],
        visible: values[34],
      };
    }
    let ridge;
    function ridges(w, h, gray, light = false) {
      check(
        valid(w, h) &&
          gray instanceof Uint8Array &&
          gray.length === w * h &&
          typeof light === "boolean",
        "Expected a monochrome camera frame.",
      );
      ridge ??= engine(root.RF_CONTRAST_WASM);
      const a = arena(ridge),
        input = a.take(w * h),
        output = a.take(w * h),
        buffer = a.finish();
      new Uint8Array(buffer, input, w * h).set(gray);
      check(
        ridge.rf_contrast(w, h, 6, Number(light), input, output) === 0,
        "Unsupported local contrast.",
      );
      return new Uint8Array(buffer, output, w * h).slice();
    }
    return { pins, curve, ridges };
  }
  function isPath(x, n) {
    return (
      Array.isArray(x) &&
      x.length === n &&
      x.every(
        (p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite),
      )
    );
  }
  function valid(w, h) {
    return [w, h].every((n) => Number.isInteger(n) && n >= 32 && n <= 1920);
  }
  function luminance(rgba) {
    const gray = new Uint8Array(rgba.length / 4);
    for (let i = 0, j = 0; i < gray.length; i++, j += 4)
      gray[i] =
        (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2] + 128) >> 8;
    return gray;
  }
  function reader(api, w, h, mode = "tags") {
    check(valid(w, h), "Use a clear overhead shot of the whole table.");
    const ends = [],
      pictures = new Map(),
      notes = [];
    check(["tags", "features"].includes(mode), "Unknown tracking method.");
    const feature = mode === "features" ? root.RF_VIDEO.tracker() : null;
    let areas,
      previous = null,
      velocity = [
        [0, 0],
        [0, 0],
      ];
    function measure(pixels) {
      check(ends.length < 240, "Trim the video to at most one minute.");
      if (!feature) return api.pins(w, h, pixels, ends.at(-1));
      check(pixels.length === 4 * w * h, "Wrong frame size.");
      if (!ends.length)
        return {
          code: 6,
          xy: [
            [0, 0],
            [0, 0],
          ],
          area: [0, 0],
          rival: [0, 0],
        };
      return feature(w, h, previous, luminance(pixels), ends.at(-1), velocity);
    }
    // The caller can ask the operator to mark a missed tag. No hold-last
    // or interpolation silently replaces a missing endpoint observation.
    function accept(pixels, result, corrected = {}) {
      const t = ends.length;
      check(pixels.length === 4 * w * h, "A frame changed size.");
      const points = result.xy.map((p, k) => {
        const v = corrected[k] ?? p;
        const key = k ? "blue" : "red";
        check(
          !(result.code & (2 << k)) || corrected[k],
          "Locate the " + key + " tag at " + (t * 0.25).toFixed(2) + " s.",
        );
        check(
          isPath([v], 1) && v[0] >= 0 && v[1] >= 0 && v[0] < w && v[1] < h,
          "Select the center of the tag inside the image.",
        );
        return v.slice();
      });
      check(
        dist(...points) > (t ? 6 : Math.max(28, 0.07 * Math.max(w, h))),
        t
          ? "The tags overlap. Trim the recording before they touch."
          : "Start with both tags clearly separated.",
      );
      if (!t) areas = result.area.map((v, i) => (corrected[i] ? 0 : v));
      notes.push(
        result.area.map((v, i) =>
          corrected[i]
            ? feature && !t
              ? "initial point"
              : "clicked"
            : feature &&
                (result.scores[i][2] < 0.7 ||
                  result.scores[i][3] < 0.13 ||
                  result.scores[i][4] > 1)
              ? "weak match"
              : result.rival[i] > 0.35
                ? "second color match"
                : areas[i] && (v < 0.5 * areas[i] || v > 2 * areas[i])
                  ? "size changed"
                  : t && dist(points[i], ends.at(-1)[i]) > 0.08 * Math.max(w, h)
                    ? "large step"
                    : "",
        ),
      );
      if (feature) {
        previous = luminance(pixels);
        if (t)
          velocity = points.map((pt, i) =>
            corrected[i] ? [0, 0] : K.diff(pt, ends.at(-1)[i]),
          );
      }
      ends.push(points);
      if (t === 0 || shots.includes(t)) pictures.set(t, luminance(pixels));
    }
    function route({ point = null, light = false, ridge = false } = {}) {
      check(ends.length, "Read the first frame first.");
      check(typeof ridge === "boolean", "Choose the contrast setting.");
      const frame = ridge
        ? api.ridges(w, h, pictures.get(0), light)
        : pictures.get(0);
      const args = {
        light: ridge ? false : light,
        point,
        radius: Math.min(
          w / 8,
          Math.max(2, ...(areas ?? []).map((a) => 1 + Math.sqrt(a / Math.PI))),
        ),
      };
      const main = api.curve(w, h, frame, ends[0], args);
      const other = api.curve(w, h, frame, ends[0], {
        ...args,
        alternative: main.xy,
      });
      const differences = main.xy.map((p, i) => dist(p, other.xy[i]));
      const node = differences.indexOf(Math.max(...differences));
      return {
        main,
        other,
        point,
        light,
        ridge,
        node,
        difference: differences[node],
      };
    }
    return { measure, accept, route, w, h, ends, notes, pictures, mode };
  }
  function base() {
    return {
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
  }
  function menu() {
    const laws = [];
    for (const law of K.types)
      for (const k of [0.2, 20])
        for (const d of [0.02, 0.2])
          for (const memory of [1, 0.25])
            laws.push({
              ...base(),
              law,
              hub: k,
              plug: k,
              memory,
              drag: law === "viscous" ? d : d * 0.1,
              rounding: law === "slider" ? 0.13 : 0.04,
            });
    return laws;
  }
  // Compare only the four calibration exposures. A clipped normal contributes
  // the capped cost. Other wires, shadows and highlights can mimic ridges.
  function evidence(path, images, { w, h, ppm, light, bottom = h - 1 }) {
    const samples = [];
    for (const tick of shots) {
      const image = images.get(tick),
        points = path[tick][0];
      for (let j = 0; j < 33; j++) {
        const s = 2.25 + (10.5 * j) / 32,
          k = Math.floor(s);
        const a = points[k],
          b = points[k + 1],
          p = K.lerp(a, b, s - k),
          dx = b[0] - a[0],
          dy = b[1] - a[1],
          L = Math.hypot(dx, dy);
        let score = 14;
        if (L > 1e-8) {
          const z = [];
          for (let offset = -28; offset <= 28; offset += 2) {
            const u = Math.round(ppm * (p[0] - (0.001 * offset * dy) / L)),
              v = Math.round(bottom - ppm * (p[1] + (0.001 * offset * dx) / L));
            if (u < 0 || v < 0 || u >= w || v >= h) break;
            const value = image[v * w + u];
            z.push(light ? 255 - value : value);
          }
          if (z.length === 29) {
            const back = mean(z);
            for (let i = 0; i < 29; i++)
              score = Math.min(
                score,
                Math.abs(i * 2 - 28) +
                  0.27 * Math.max(0, 50 - Math.max(0, back - z[i])),
              );
          }
        }
        samples.push(score);
      }
    }
    return mean(samples);
  }
  function identify(program, images, view, run) {
    // Truncate the boundary program first, so the selected law cannot
    // depend on unseen actions or on whether a later rollout is stable.
    const start = {
      ...program,
      ends: program.ends.slice(0, through + 1),
      turns: program.turns.slice(0, through + 1),
    };
    const records = menu()
      .map((law) => {
        const path = run({ ...start, law }).output;
        return { law, loss: evidence(path, images, view) };
      })
      .sort((x, y) => x.loss - y.loss);
    const scores = records.map((r) =>
        Math.exp(-(r.loss - records[0].loss) / 0.75),
      ),
      total = K.sum(scores);
    records.forEach((r, i) => {
      r.weight = scores[i] / total;
    });
    return records;
  }
  // Rebuild the base and selected laws. Calibration photographs are private
  // and optional, so scores can be checked for consistency only.
  let replay;
  function checkFit(doc) {
    const { ranked, through } = doc.identification;
    const matches = (a, b) => Object.keys(b).every((k) => a[k] === b[k]);
    const laws = menu();
    const scores = ranked.map((x) =>
      Math.exp(-(x.loss - ranked[0].loss) / 0.75),
    );
    const total = K.sum(scores);
    check(
      doc.program.format === "rf-planar/1" &&
        matches(doc.program.law, base()) &&
        ranked.every(
          (r, i) =>
            (i === 0 || r.loss >= ranked[i - 1].loss) &&
            Math.abs(r.weight - scores[i] / total) < 1e-10,
        ) &&
        laws.every((law) => ranked.some((r) => matches(r.law, law))),
      "Inconsistent opening fit, model family or weights.",
    );
    replay ??= K.engine(
      Uint8Array.from(atob(root.RF_PLANAR_WASM), (s) => s.charCodeAt(0)),
    );
    const first = replay(doc.program).output,
      rest = replay({ ...doc.program, law: ranked[0].law }).output;
    check(
      doc.paths.fitted.every(([row], t) =>
        row.every(
          (pt, j) => K.dist(pt, (t <= through ? first : rest)[t][0][j]) <= 1e-7,
        ),
      ),
      "Stored fitted history disagrees with simulation.",
    );
  }
  function build(tape, route, mm, run, { fit = true, example = false } = {}) {
    const { w, h, ends: history, pictures } = tape,
      n = history.length;
    check(n >= 4, "Use at least one second of movement.");
    check(
      !fit || n >= 17,
      "Record at least 4.25 seconds for automatic fitting, or leave Fit off.",
    );
    check(
      Number.isFinite(mm) && mm >= 30 && mm <= 5000,
      "Enter the first center-to-center separation in millimetres, from 30 to 5,000.",
    );
    const ppm = (dist(...history[0]) * 1000) / mm;
    const bottom =
      tape.survey?.origin === "lower-left"
        ? (tape.survey.height * ppm) / 1000
        : h - 1;
    const metric = ([x, y]) => [x / ppm, (bottom - y) / ppm];
    const ends = history.map((pair) => [pair.map(metric)]);
    const start = K.seed({ ends }, [route.main.xy.map(metric)]);
    const zero = [0, 0],
      plane = [
        [0.5 / w, 1 - 0.5 / h],
        [ppm / w, 0],
        [0, -ppm / h],
        zero,
        zero,
        zero,
      ];
    const program = K.validate({
      format: "rf-planar/1",
      dt: 0.25,
      start,
      ends,
      turns: history.map(() => [[0, 0]]),
      law: base(),
    });
    const doc = {
      format: "rf-planar-session/1",
      kind: "clip",
      title: example ? "Practice cable" : "Single cable",
      program,
      plane: tape.plane ?? plane,
      fixture: tape.plane ?? plane,
      turn_source: "assumed zero",
      trace: {},
      paths: {},
      observations: null,
      capture: {
        mm,
        ppm,
        assumed: example,
        mode: tape.mode,
        survey: tape.survey ?? null,
        widthPx: w,
        heightPx: h,
        light: route.light,
        source: example ? "example" : "user",
        ridge: route.ridge ?? false,
        waypoint: route.point,
        support: route.main.support,
        difference_mm: (1000 * route.difference) / ppm,
        notes: tape.notes,
      },
    };
    if (fit) {
      const ranked = identify(
        program,
        pictures,
        { w, h, ppm, light: route.light, bottom },
        run,
      );
      const a = run(program).output,
        b = run({ ...program, law: ranked[0].law }).output;
      doc.identification = { ranked, through };
      doc.paths.fitted = a.slice(0, through + 1).concat(b.slice(through + 1));
    }
    return K.session(doc);
  }
  // An analytic test pattern drawn as pixels. The camera reader does
  // not receive the underlying centerline or the simulated tag locations.
  function demo(ctx, t) {
    const w = ctx.canvas.width,
      h = ctx.canvas.height;
    ctx.fillStyle = "#efece4";
    ctx.fillRect(0, 0, w, h);
    const sx = w / 768,
      sy = h / 436;
    const phase = (Math.max(0, t - 1) * Math.PI) / 20;
    const a = [112 + 22 * Math.sin(0.8 * phase), 220 + 30 * Math.sin(phase)],
      b = [656 - 50 * (1 - Math.cos(phase)), 220 + 63 * Math.sin(phase * 0.8)];
    ctx.lineCap = "round";
    ctx.strokeStyle = "#252c31";
    ctx.lineWidth = 7 * sx;
    ctx.beginPath();
    for (let i = 0; i <= 180; i++) {
      const f = i / 180;
      const x =
        a[0] + (b[0] - a[0]) * f + 4 * Math.sin(phase) * Math.sin(Math.PI * f);
      const y =
        a[1] +
        (b[1] - a[1]) * f -
        (87 + 64 * (1 - Math.cos(phase)) * 0.5) * Math.sin(Math.PI * f) +
        43 * Math.sin(phase) * Math.sin(2 * Math.PI * f);
      if (!i) ctx.moveTo(sx * x, sy * y);
      else ctx.lineTo(sx * x, sy * y);
    }
    ctx.stroke();
    for (const [point, color] of [
      [a, "#e32833"],
      [b, "#2040e8"],
    ]) {
      ctx.beginPath();
      ctx.arc(sx * point[0], sy * point[1], 14 * sx, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }
  }
  root.RF_VIDEO = {
    instruments,
    reader,
    luminance,
    build,
    identify,
    checkFit,
    menu,
    evidence,
    demo,
    through,
  };
})(globalThis);
