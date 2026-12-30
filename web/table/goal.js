// Interactive comparison of actions on a known single-cable prefix.
(function (root) {
  "use strict";
  const C = root.RF_CHOICE,
    K = root.RF_TABLE,
    { check, dist, plus, diff, clamp } = K;
  const mm = (x) => [x[0] * 1000, x[1] * 1000],
    f = (x) => x.toFixed(1),
    signed = (x) => (x > 0 ? "+" : "") + f(x),
    units = (x) => f(x) + " mm";
  function point(center, n, x) {
    return plus(center, n, x);
  }
  function scaleMap(w, h, box) {
    const width = box.high[0] - box.low[0],
      height = box.high[1] - box.low[1],
      pad = w < 450 ? 23 : 38;
    const zoom = Math.max(
      1e-6,
      Math.min(
        (w - 2 * pad) / Math.max(40, width),
        (h - 2 * pad) / Math.max(40, height),
      ),
    );
    const center = K.lerp(box.low, box.high, 0.5);
    return {
      zoom,
      screen: (p) => [
        w / 2 + zoom * (p[0] - center[0]),
        h / 2 - zoom * (p[1] - center[1]),
      ],
      invert: (p) => [
        center[0] + (p[0] - w / 2) / zoom,
        center[1] - (p[1] - h / 2) / zoom,
      ],
    };
  }
  function limits(set, goal) {
    const pts = set.responses.flatMap((q) => q.current.map(mm));
    const x = pts.map((p) => p[0]).concat(goal[0]),
      y = pts.map((p) => p[1]).concat(goal[1]);
    return {
      low: [Math.min(...x) - set.reach, Math.min(...y) - set.reach],
      high: [Math.max(...x) + set.reach, Math.max(...y) + set.reach],
    };
  }
  function viewport(c) {
    const width = c.clientWidth,
      height = c.clientHeight,
      ratio = Math.min(2, root.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(width * ratio)),
      h = Math.max(1, Math.round(height * ratio));
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    const ctx = c.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return { ctx, width, height };
  }
  function line(ctx, pts, color, size = 1, dash = []) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = size;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.setLineDash(dash);
    pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p)));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function dot(ctx, [x, y], r, color, outline = null) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (color) {
      ctx.fillStyle = color;
      ctx.fill();
    }
    if (outline) {
      ctx.strokeStyle = outline;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
  }
  function label(canvas, pos, text, bg, fg) {
    const { ctx: c, width: w, height: h } = canvas;
    c.font = '500 12px "IBM Plex Sans", sans-serif';
    c.textAlign = "center";
    c.textBaseline = "middle";
    const r = Math.ceil(c.measureText(text).width / 2 + 6);
    const x = clamp(pos[0], r + 3, w - r - 3),
      y = clamp(pos[1], 13, h - 13);
    c.beginPath();
    c.roundRect(x - r, y - 10, r * 2, 20, 5);
    c.fillStyle = bg;
    c.fill();
    c.fillStyle = fg;
    c.fillText(text, x, y);
  }
  function overlay(canvas, z) {
    const v = viewport(canvas),
      { ctx: c, width: w, height: h } = v;
    if (w < 50 || h < 50) return;
    c.fillStyle = "#0f262b";
    c.fillRect(0, 0, w, h);
    if (!z?.report) return;
    const { report, answer } = z,
      { goal, set, j, question } = report,
      { selected } = question;
    const map = scaleMap(w, h, z.bounds);
    const screen = map.screen;
    const tick = set.tick,
      end = set.handle * 15;
    const p0 = screen(mm(set.responses[0].current[end]));
    const cell =
      [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000].find(
        (v) => v * map.zoom >= 40,
      ) || 10000;
    const pitch = cell * map.zoom;
    const off = screen([0, 0]);
    if (pitch >= 10) {
      for (let x = ((off[0] % pitch) + pitch) % pitch; x < w; x += pitch)
        line(
          c,
          [
            [x, 0],
            [x, h],
          ],
          "#203a3e",
        );
      for (let y = ((off[1] % pitch) + pitch) % pitch; y < h; y += pitch)
        line(
          c,
          [
            [0, y],
            [w, y],
          ],
          "#203a3e",
        );
    }
    const active = answer.mismatch ? set.entries.map((_, i) => i) : answer.keep;
    for (const index of active) {
      const pos = set.responses[index].current.map((t) => screen(mm(t)));
      line(c, pos, "rgba(172,200,205,.28)", 1.05);
    }
    for (const move of set.moves) {
      const pt = screen(plus(mm(set.responses[0].current[end]), move));
      dot(c, pt, 2.5, "#86aaa8");
    }
    if (!answer.mismatch) {
      const path = answer.path.at(-1).map((q) => screen(mm(q)));
      const grip = path[end];
      for (const index of active) {
        const p = set.responses[index].traces[answer.action].at(-1)[j];
        dot(c, screen(mm(p)), 3, "rgba(92,227,207,.32)");
      }
      line(c, path, "#58ead1", 3.3);
      line(c, [path[j], screen(goal)], "#f6be6c", 1.6, [4, 4]);
      line(c, [p0, grip], "#65ebda", 1.8, [3, 3]);
      dot(c, p0, 4.5, "#113638", "#acc0c3");
      dot(c, grip, 6, "#063d40", "#61ecd3");
      dot(c, path[j], 5, "#0e3735", "#68ffda");
      label(v, [path[j][0], path[j][1] + 21], "P" + j, "#135457", "#e1ffff");
    }
    if (selected) {
      const { origin, axis, z: values, node } = selected;
      const lo = Math.min(...values) - question.bound,
        hi = Math.max(...values) + question.bound;
      const extent = Math.max(33 / map.zoom, -lo, hi);
      const a = screen(point(origin, axis, -extent)),
        b = screen(point(origin, axis, extent));
      line(c, [a, b], "#a991d8", 1.5, [6, 4]);
      for (const z of values)
        dot(c, screen(point(origin, axis, z)), 2.25, "rgba(224,203,255,.50)");
      dot(c, screen(origin), 3, "#0c2730", "#caa8fa");
      if (answer.value !== null)
        dot(
          c,
          screen(point(origin, axis, answer.value)),
          4.8,
          answer.mismatch ? "#ff8d88" : "#fff",
          "#a687dd",
        );
      label(v, [b[0], b[1] - 13], "P" + node + " +", "#453563", "#f4edff");
    }
    const goalPixel = screen(goal);
    dot(c, goalPixel, 9, null, "#ffc465");
    for (const u of [
      [14, 0],
      [0, 14],
    ])
      line(c, [diff(goalPixel, u), plus(goalPixel, u)], "#ffc465", 1.8);
    if (w > 425)
      label(
        v,
        [goalPixel[0], goalPixel[1] - 23],
        "Target",
        "#594320",
        "#ffe4bc",
      );
    label(
      v,
      [62, 17],
      "t = " + (0.25 * tick).toFixed(2) + " s",
      "#203e43",
      "#dde8ea",
    );
    label(v, [w - 62, h - 17], "Grid " + cell + " mm", "#203e43", "#dde8ea");
    return map;
  }
  function photo(canvas, frame, matrix, item) {
    const v = viewport(canvas),
      { ctx: c, width: w, height: h } = v;
    c.fillStyle = "#10252c";
    c.fillRect(0, 0, w, h);
    const k = Math.min(w / frame.naturalWidth, h / frame.naturalHeight);
    const W = k * frame.naturalWidth,
      H = k * frame.naturalHeight,
      ox = (w - W) / 2,
      oy = (h - H) / 2;
    c.drawImage(frame, ox, oy, W, H);
    c.fillStyle = "rgba(0,0,0,.21)";
    c.fillRect(ox, oy, W, H);
    const V = root.RF_VIDEO;
    const inv = V.inv(matrix);
    const screen = (p) => {
      const [x, y] = V.project(matrix, [p[0] / 1000, p[1] / 1000]);
      return [ox + x * W, oy + y * H];
    };
    const { axis, origin, z, node } = item;
    const length = Math.max(50, ...z.map(Math.abs)) + 10;
    const a = screen(point(origin, axis, -length)),
      b = screen(point(origin, axis, length));
    line(c, [a, b], "#39283f", 4);
    line(c, [a, b], "#e2bcff", 1.8);
    dot(c, screen(origin), 3, "#222", "#fff");
    label(v, b, "P" + node + " +", "#473051", "#fff");
    label(v, a, "−", "#473051", "#fff");
    return {
      invert: ([x, y]) => {
        check(
          x >= ox && x <= ox + W && y >= oy && y <= oy + H,
          "Mark a measured point on the image.",
        );
        return mm(V.project(inv, [(x - ox) / W, (y - oy) / H]));
      },
    };
  }
  const direction = (p, s) =>
    s.axis[0] * (p[0] - s.origin[0]) + s.axis[1] * (p[1] - s.origin[1]);
  function mapFor(doc) {
    if (doc.kind !== "clip") return;
    const p = doc.plane;
    if (p.length === 3) return p;
    check(
      p.slice(3).every((r) => r.every((x) => x === 0)),
      "This ruler requires a calibrated plane.",
    );
    return [
      [p[1][0], p[2][0], p[0][0]],
      [p[1][1], p[2][1], p[0][1]],
      [0, 0, 1],
    ];
  }
  function next() {
    return new Promise((done) =>
      requestAnimationFrame(() => requestAnimationFrame(done)),
    );
  }
  function bind({ current, preview, pause, save }) {
    const $ = (id) => document.getElementById(id),
      dialog = $("moveDialog");
    let z = null,
      sim,
      epoch = 0;
    const pending = (msg) => {
      $("movePending").textContent = msg;
    };
    for (let i = 1; i <= 14; i++) {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = "P" + i;
      $("moveNode").appendChild(opt);
    }
    function paint() {
      if (!z || !dialog.open) return;
      z.layout =
        z.photo && z.report && z.answer
          ? photo(
              $("moveMap"),
              z.photo,
              mapFor(z.parent.doc),
              z.report.question.selected,
            )
          : overlay($("moveMap"), z.answer ? z : null);
    }
    function clearAnswer() {
      if (!z) return;
      z.answer = z.photo = z.layout = null;
      $("movePreview").disabled = $("moveSave").disabled = true;
      $("moveAdvice").textContent = $("moveDetails").textContent = "";
      $("moveGuide").textContent = "";
      $("movePhoto").textContent = "Mark on film";
      paint();
    }
    function invalidate() {
      if (!z) return;
      z.report = null;
      $("moveReady").hidden = true;
      clearAnswer();
      pending("Set the target to recalculate.");
    }
    function refresh() {
      if (!z?.report || !z.answer) return;
      const { question: q, objective } = z.report,
        { selected } = q,
        answer = z.answer;
      $("moveReady").hidden = false;
      $("moveMeaning").textContent =
        objective === "miss"
          ? "Distance from your target after two seconds."
          : "Extra distance compared with the best of the 25 moves if you knew the model. A zero penalty can still miss the target.";
      $("moveBefore").textContent = units(q.before.mm);
      $("moveAfter").textContent = units(q.after);
      $("moveForm").hidden = !selected;
      $("moveKnown").textContent = !z.observed
        ? "Try simulated reading"
        : z.parent.doc.kind === "synthetic"
          ? "Use simulated point"
          : "Use tracked point";
      $("movePhoto").hidden = !z.hasFilm;
      $("movePhoto").textContent = z.photo ? "Back to map" : "Mark on film";
      $("moveClear").hidden = answer.value === null;
      $("moveMeasure").value =
        answer.value === null ? "" : String(answer.value);
      $("moveExact").textContent = selected
        ? "Origin in mm (" +
          selected.origin.join(", ") +
          ") · unit direction (" +
          selected.axis.join(", ") +
          "). Subtract the origin from P" +
          selected.node +
          ", then take the dot product with this direction."
        : "";
      $("moveAsk").textContent = selected
        ? "Measure P" +
          selected.node +
          " now. The purple ruler is centered near (" +
          selected.origin.map(f).join(", ") +
          ") mm and points about " +
          f((selected.angle * 180) / Math.PI) +
          "° counterclockwise from +X. Include alignment, calibration and rounding in the error bound."
        : objective === "miss" && q.before.mm <= q.oracle + 1e-10
          ? "Even with perfect information one response misses by " +
            units(q.oracle) +
            " or more for every offered move. Try a different grip, target or movement limit."
          : "No single projected point lowers the worst case for these models at this error bound.";
      $("moveAdvice").textContent = answer.mismatch
        ? "No model fits that offset. Nearest prediction misses by " +
          units(answer.nearest) +
          ". Check the point, scale and contact assumptions."
        : (answer.action === 0
            ? "Hold the grip."
            : "Move end " +
              z.set.handle * 15 +
              " by (" +
              answer.delta.map(signed).join(", ") +
              ") mm.") +
          " " +
          answer.keep.length +
          " responses compatible.";
      $("moveDetails").textContent = answer.mismatch
        ? "No move is issued."
        : "Worst target miss " +
          units(answer.gap) +
          " · avoidable " +
          units(answer.avoidable) +
          " · hold " +
          units(answer.noChange) +
          ". " +
          (answer.strain > 0.15
            ? "Over 15% edge strain. Check the model."
            : "");
      if (answer.value !== null && ["example", "synthetic"].includes(z.source))
        $("moveDetails").textContent +=
          z.source === "example"
            ? " Simulated reading from the first model."
            : " Simulated reference.";
      $("movePreview").disabled = !!answer.mismatch;
      $("moveSave").disabled = false;
      $("moveGuide").textContent = z.photo
        ? "Click the identified material point. Only its signed coordinate is used."
        : selected
          ? "Gold target · gray alternatives · teal simulated example · purple ruler. Change target by clicking."
          : "Gold target · gray alternatives · teal simulated example. Change target by clicking.";
      paint();
    }
    function ask(mm, source = "entered") {
      if (!z?.report?.question.selected) return;
      try {
        check(
          mm === null || Number.isFinite(mm),
          "Enter a signed offset in millimetres.",
        );
        z.answer = C.apply(z.report, mm);
        z.source = mm === null ? "none" : source;
        z.photo = null;
        pending("");
        refresh();
      } catch (err) {
        clearAnswer();
        pending(err.message);
      }
    }
    function compute(reset) {
      if (!z?.set) return;
      invalidate();
      try {
        const j = +$("moveNode").value;
        if (reset) {
          const now = mm(z.set.responses[0].current[j]);
          const center = z.set.responses.reduce(
            (p, x) => plus(p, mm(x.current[j]), 1 / z.set.responses.length),
            [0, 0],
          );
          const goal = [
            Math.round(center[0] + z.set.reach * 0.35),
            Math.round(
              center[1] +
                (Math.abs(now[1] - center[1]) > 40 ? 0 : z.set.reach * 0.3),
            ),
          ];
          $("moveX").value = String(goal[0]);
          $("moveY").value = String(goal[1]);
        }
        const goal = ["moveX", "moveY"].map((id) => {
          const value = $(id).value.trim();
          check(
            value !== "" &&
              Number.isFinite(+value) &&
              Math.abs(+value) <= 90000,
            "Check the target coordinates in millimetres.",
          );
          return +value;
        });
        check($("moveRadius").value.trim(), "Choose a reading error bound.");
        z.report = C.design(
          z.set,
          j,
          goal,
          +$("moveRadius").value,
          $("moveMetric").value,
        );
        z.bounds = limits(z.set, goal);
        z.answer = C.apply(z.report);
        z.source = "none";
        pending("");
        refresh();
      } catch (err) {
        invalidate();
        pending(err.message);
      }
    }
    async function recalc(reset = false) {
      const version = ++epoch;
      if (!z) return;
      z.set = null;
      invalidate();
      $("moveMap").style.cursor = "progress";
      pending("Testing 25 possible moves…");
      paint();
      await next();
      if (version !== epoch || !z) return;
      try {
        sim ??= C.engine(
          Uint8Array.from(atob(root.RF_OPTION_WASM), (s) => s.charCodeAt(0)),
        );
        const { program, selected } = z.parent;
        check($("moveEnd").value.trim(), "Choose the end to move.");
        const nextSet = await C.interactive(
          program,
          z.tick,
          selected,
          +$("moveReach").value,
          +$("moveEnd").value,
          sim,
          async (count, total) => {
            if (version !== epoch || !z) return false;
            pending(
              "Testing 25 moves · " + count + " of " + total + " responses",
            );
            await new Promise((resolve) => requestAnimationFrame(resolve));
            return version === epoch && !!z;
          },
        );
        if (!nextSet || version !== epoch || !z) return;
        z.set = nextSet;
        $("moveMap").style.cursor = "crosshair";
        compute(reset);
      } catch (err) {
        if (version !== epoch || !z) return;
        z.set = null;
        invalidate();
        pending(err.message);
        $("moveMap").style.cursor = "default";
      }
    }
    $("moveOpen").onclick = async () => {
      const s = current();
      if (!s || s.invalid || s.reading) return;
      pause();
      const tick = s.tick;
      const known = s.doc.observations && !s.edited;
      z = {
        parent: s,
        tick,
        observed: known ? s.doc.observations[tick][s.selected] : null,
        hasFilm: !!(mapFor(s.doc) && s.frames.length && !s.edited),
      };
      $("moveSource").textContent =
        "Lead " +
        "ABCD"[s.selected] +
        " · state at " +
        (tick * 0.25).toFixed(2) +
        " s from the supplied start and grips. Using the editable law plus 24 settings and both bend directions. No learned correction.";
      $("moveNode").value = String(clamp(s.selectedNode, 1, 14));
      $("moveEnd").value = "1";
      $("moveReach").value = "90";
      $("moveMetric").value = "miss";
      $("moveRadius").value = "4";
      $("moveMeaning").textContent = "";
      dialog.showModal();
      return recalc(true);
    };
    dialog.onclose = () => {
      z = null;
      epoch++;
    };
    $("moveClose").onclick = () => dialog.close();
    $("moveX").oninput = $("moveY").oninput = invalidate;
    $("moveMeasure").oninput = () => {
      clearAnswer();
      $("moveClear").hidden = false;
      pending("Apply or clear this reading.");
    };
    $("moveNode").onchange = () => compute(true);
    $("moveEnd").onchange = $("moveReach").onchange = () => recalc(false);
    $("moveAim").onclick =
      $("moveMetric").onchange =
      $("moveRadius").onchange =
        () => compute(false);
    $("moveAccept").onclick = () => {
      if (!$("moveMeasure").value.trim()) {
        clearAnswer();
        $("moveClear").hidden = false;
        pending("Enter a reading or choose an available source.");
        return;
      }
      ask(+$("moveMeasure").value);
    };
    $("moveKnown").onclick = () => {
      const s = z?.report?.question.selected;
      if (!s) return;
      if (z.observed)
        ask(
          direction(mm(z.observed[s.node]), s),
          z.parent.doc.kind === "synthetic" ? "synthetic" : "tracked",
        );
      else ask(s.z[0], "example");
    };
    $("movePhoto").onclick = () => {
      if (!z?.report?.question.selected || !z.hasFilm) return;
      if (z.photo) {
        z.photo = null;
        refresh();
        return;
      }
      const q = z,
        report = z.report,
        previous = z.answer;
      const image = new Image();
      image.onload = () => {
        if (q === z && report === z.report && previous === z.answer) {
          if (!z.answer) {
            z.answer = C.apply(z.report);
            z.source = "none";
          }
          q.photo = image;
          refresh();
        }
      };
      image.onerror = () =>
        pending("Frame unavailable. Use an independent reading.");
      image.src = "data:image/jpeg;base64," + z.parent.frames[z.tick];
    };
    $("moveClear").onclick = () => ask(null);
    $("moveMap").onclick = (e) => {
      if (!z?.report || !z.layout) return;
      const r = $("moveMap").getBoundingClientRect();
      try {
        const p = z.layout.invert([e.clientX - r.left, e.clientY - r.top]);
        if (z.photo) {
          ask(direction(p, z.report.question.selected), "film");
          return;
        }
        $("moveX").value = String(+p[0].toFixed(1));
        $("moveY").value = String(+p[1].toFixed(1));
        compute(false);
      } catch (err) {
        pending(err.message);
      }
    };
    $("moveSave").onclick = () => {
      if (z?.report && z.answer)
        save(C.record(z.report, z.answer.value, z.source));
    };
    $("movePreview").onclick = () => {
      if (!z?.answer || z.answer.mismatch) return;
      const active = z;
      preview(active.answer.program, active.parent, active.tick + 8);
      dialog.close();
    };
    new ResizeObserver(paint).observe($("moveBoard"));
  }
  C.dialog = { bind, overlay, mapFor, photo, direction };
})(globalThis);
