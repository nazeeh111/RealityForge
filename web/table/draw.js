// Drawing functions confine camera projection to a view. All distances
// and action edits refer to the underlying metric plane.
(function (root) {
  "use strict";
  const F = root.RF_TABLE;
  const teal = "#59ead0",
    orange = "#ffbd69",
    plum = "#c8a9ff";
  const letters = "ABCD";
  function start(canvas) {
    const c = canvas.getContext("2d"),
      w = canvas.clientWidth,
      h = canvas.clientHeight,
      ratio = Math.min(2, root.devicePixelRatio || 1);
    if (!w || !h) return null;
    if (
      canvas.width !== Math.round(w * ratio) ||
      canvas.height !== Math.round(h * ratio)
    ) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    c.clearRect(0, 0, w, h);
    return { c, w, h };
  }
  function bounds(x, other) {
    let low = [Infinity, Infinity],
      top = [-Infinity, -Infinity];
    for (const seq of [x, other]) {
      if (!seq) continue;
      for (const frame of seq)
        for (const lead of frame)
          for (const p of lead)
            for (const d of [0, 1]) {
              low[d] = Math.min(low[d], p[d]);
              top[d] = Math.max(top[d], p[d]);
            }
    }
    return { low, top };
  }
  function view(size, extent, img, projection) {
    const { w, h } = size;
    if (img && projection) {
      const ratio =
        (img.naturalWidth || img.width) / (img.naturalHeight || img.height);
      const dx = Math.min(w, h * ratio),
        dy = dx / ratio;
      const left = (w - dx) / 2,
        top = (h - dy) / 2;
      if (projection.length === 3) {
        const V = root.RF_VIDEO,
          back = V.inv(projection);
        return {
          video: true,
          region: [left, top, dx, dy],
          metric: ([u, v]) =>
            V.project(back, [(u - left) / dx, (v - top) / dy]),
          screen: (p) => {
            const [a, b] = V.project(projection, p);
            return [left + a * dx, top + b * dy];
          },
        };
      }
      return {
        video: true,
        region: [left, top, dx, dy],
        screen: ([x, y]) => {
          const basis = [1, x, y, x * y, x * x, y * y];
          let a = 0,
            b = 0;
          for (let j = 0; j < 6; j++) {
            a += basis[j] * projection[j][0];
            b += basis[j] * projection[j][1];
          }
          return [left + a * dx, top + b * dy];
        },
      };
    }
    const { low, top } = extent,
      mid = F.lerp(low, top, 0.5);
    const margin = w < 500 ? 28 : 52,
      scale = Math.min(
        (w - 2 * margin) / Math.max(top[0] - low[0], 0.02),
        (h - 2 * margin) / Math.max(top[1] - low[1], 0.02),
      );
    return {
      video: false,
      scale,
      screen: ([x, y]) => [
        w / 2 + (x - mid[0]) * scale,
        h / 2 - (y - mid[1]) * scale,
      ],
      inverse: ([x, y]) => [
        mid[0] + (x - w / 2) / scale,
        mid[1] - (y - h / 2) / scale,
      ],
    };
  }
  function line(c, p, q) {
    c.beginPath();
    c.moveTo(...p);
    c.lineTo(...q);
    c.stroke();
  }
  function circle(c, p, r, fill, edge, width = 1) {
    c.beginPath();
    c.arc(p[0], p[1], r, 0, Math.PI * 2);
    if (fill) {
      c.fillStyle = fill;
      c.fill();
    }
    if (edge) {
      c.lineWidth = width;
      c.strokeStyle = edge;
      c.stroke();
    }
  }
  function box(c, x, y, w, h, r, fill, edge) {
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fillStyle = fill;
    c.fill();
    if (edge) {
      c.strokeStyle = edge;
      c.lineWidth = 1;
      c.stroke();
    }
  }
  function label(c, p, text, fg, bg, w = 50) {
    c.font = '500 12px "IBM Plex Sans",sans-serif';
    c.textBaseline = "middle";
    c.textAlign = "center";
    box(c, p[0] - w / 2, p[1] - 10, w, 20, 5, bg);
    c.fillStyle = fg;
    c.fillText(text, ...p);
  }
  function grid(st, v) {
    const { c, w, h } = st;
    const bg = c.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, "#132e33");
    bg.addColorStop(1, "#0d2126");
    c.fillStyle = bg;
    c.fillRect(0, 0, w, h);
    const scale = v.scale,
      origin = v.screen([0, 0]);
    const exp = Math.pow(10, Math.floor(Math.log10(75 / scale)));
    const step = [1, 2, 5, 10].map((x) => x * exp).find((x) => x * scale >= 48);
    const pitch = step * scale,
      rx = ((origin[0] % pitch) + pitch) % pitch,
      ry = ((origin[1] % pitch) + pitch) % pitch;
    c.lineWidth = 1;
    c.strokeStyle = "rgba(159,198,200,.105)";
    c.beginPath();
    for (let x = rx; x < w; x += pitch) {
      c.moveTo(Math.round(x) + 0.5, 0);
      c.lineTo(Math.round(x) + 0.5, h);
    }
    for (let y = ry; y < h; y += pitch) {
      c.moveTo(0, Math.round(y) + 0.5);
      c.lineTo(w, Math.round(y) + 0.5);
    }
    c.stroke();
    c.fillStyle = "#50666b";
    for (let x = rx; x < w; x += pitch)
      for (let y = ry; y < h; y += pitch) c.fillRect(x - 1, y - 1, 2, 2);
    const y = h - 17;
    c.lineWidth = 1.5;
    c.strokeStyle = "#c6dada";
    line(c, [16, y], [16 + pitch, y]);
    for (const x of [16, 16 + pitch]) line(c, [x, y - 4], [x, y + 4]);
    c.textBaseline = "bottom";
    c.font = '11px "IBM Plex Mono",monospace';
    c.textAlign = "left";
    c.fillStyle = "#d1e2e2";
    c.fillText(Number((step * 1000).toPrecision(4)) + " mm", 16, y - 6);
  }
  function path(c, points, color, width, dash = []) {
    c.lineJoin = "round";
    c.lineCap = "round";
    c.strokeStyle = color;
    c.lineWidth = width;
    c.setLineDash(dash);
    c.beginPath();
    c.moveTo(...points[0]);
    for (const p of points.slice(1)) c.lineTo(...p);
    c.stroke();
    c.setLineDash([]);
  }
  function plug(c, center, angle, selected, handle, small, hub, video) {
    c.save();
    c.translate(...center);
    if (!video) {
      c.rotate(-angle);
      const s = small ? 0.66 : 1;
      c.scale(s, s);
      const half = hub ? 19 : 15;
      box(c, -half + 1, -half + 3, half * 2, half * 2, 5, "#09191dba");
      box(
        c,
        -half,
        -half,
        half * 2,
        half * 2,
        5,
        handle ? "#324f56" : "#263e43",
        handle ? "#dcfcff" : "#6c8486",
      );
      for (const sign of [-1, 1])
        for (const v of [-1, 1])
          circle(c, [sign * (half - 4), v * (half - 4)], 1.2, "#8aa3a7", null);
      circle(c, [0, 0], 8, "#0f1f25", selected ? teal : "#90abae", 1.4);
      c.lineWidth = 2;
      c.strokeStyle = handle ? "#fff" : "#9ebcbf";
      line(c, [0, -4], [0, -9]);
      circle(c, [0, 0], 3.3, handle ? teal : "#9bbabf", null);
    } else {
      circle(c, [0, 0], 6, "#112024b0", selected ? teal : "#e9faf8", 1.5);
    }
    c.restore();
  }
  function draw(canvas, s) {
    const size = start(canvas);
    if (!size) return;
    const { w, h, c } = size,
      {
        tick,
        selected,
        program,
        doc,
        path: sequence,
        pair,
        photo,
        showRef,
        alternative,
        hint,
        selectedNode,
      } = s;
    const v = view(size, s.extent, photo, doc.plane),
      map = v.screen;
    c.save();
    if (v.video) {
      c.fillStyle = "#0e1f23";
      c.fillRect(0, 0, w, h);
      c.drawImage(photo, ...v.region);
      c.fillStyle = "rgba(5,20,27,.28)";
      c.fillRect(...v.region);
    } else grid(size, v);
    const row = sequence[tick],
      screen = row.map((lead) => lead.map(map));
    const y =
      showRef && doc.observations
        ? doc.observations[tick].map((lead) => lead.map(map))
        : null;
    const small = w < 480;
    const order = row
      .map((_, i) => i)
      .filter((k) => k !== selected)
      .concat(selected);
    if (y)
      for (const j of order) {
        path(c, y[j], "rgba(0,0,0,.39)", 4.5);
        path(
          c,
          y[j],
          orange,
          j === selected ? 2.8 : 2.1,
          small ? [4, 3] : [7, 4],
        );
      }
    if (alternative)
      path(
        c,
        alternative[tick][selected].map(map),
        plum,
        small ? 1.6 : 2.4,
        [4, 4],
      );
    if (y) {
      for (let i = 2; i < 14; i++) {
        const a = y[selected][i],
          b = screen[selected][i];
        if (F.dist(a, b) > 3) path(c, [a, b], "rgba(255,204,121,.72)", 1.1);
      }
    }
    for (const j of order) {
      const wire = screen[j],
        on = j === selected;
      path(c, wire, "rgba(1,22,25,.78)", on ? 6 : 4.5);
      path(c, wire, on ? teal : "#60c4ba", on ? (small ? 2.8 : 3.7) : 2.3);
      if (on)
        for (let i = 1; i < 15; i++)
          circle(c, wire[i], small ? 2 : 2.9, "#172e34", teal, 1.5);
    }
    if (s.probe && s.instability) {
      const { node } = s.probe;
      const positions = [s.instability.a, s.instability.b].map((x) =>
        map(x[tick][selected][node]),
      );
      path(c, positions, "#efe5ff", 1.7, [3, 4]);
      positions.forEach((pt) => circle(c, pt, 6, "#1d3345", "#e8dfff", 2.2));
      const center = F.lerp(...positions, 0.5);
      label(
        c,
        [F.clamp(center[0], 41, w - 41), F.clamp(center[1], 14, h - 14)],
        s.probe.gap.toFixed(1) + " mm",
        "#efe6ff",
        "#432856",
        78,
      );
    }
    if (s.ruler) {
      const z = s.ruler;
      const pos = (mm) => F.measurement.mark(v, z, mm);
      const scale = F.dist(pos(0), pos(1));
      const span = Math.min(
        F.rulerLimit,
        Math.max(30, Math.ceil(72 / Math.max(0.01, scale) / 10) * 10),
      );
      const end = pos(span),
        origin = pos(0),
        start = pos(-span);
      path(c, [start, end], "#2e1c49", 5);
      path(c, [start, end], plum, 2);
      if (scale > 0.05) {
        const d = F.diff(pos(1), origin),
          side = [-d[1] / scale, d[0] / scale];
        for (let k = -span; k <= span; k += 10) {
          const p = pos(k);
          path(c, [F.plus(p, side, -4), F.plus(p, side, 4)], plum, 1.5);
        }
      }
      circle(c, origin, 5, "#2c2044", "#eadfff", 1.7);
      if (Number.isFinite(z.mm))
        circle(c, pos(z.mm), 6, "#fff0aa", "#231435", 2.2);
      for (const [p, sign] of [
        [start, "−"],
        [end, "+"],
      ]) {
        label(
          c,
          [F.clamp(p[0], 33, w - 33), F.clamp(p[1], 14, h - 14)],
          sign + span + " mm",
          "#fff",
          "#4c316a",
          64,
        );
      }
    }
    if (s.ray) {
      const { center, normal, mm, node, cable } = s.ray;
      const a = map(F.plus(center, normal, -0.048)),
        b = map(F.plus(center, normal, 0.048));
      path(c, [a, b], mm === null ? "#ff8a72" : plum, 2.8);
      if (mm !== null)
        circle(
          c,
          map(F.plus(center, normal, 0.001 * mm)),
          5,
          "#e8dffc",
          "#65428c",
          2,
        );
      if (!small)
        label(
          c,
          [F.clamp(b[0], 46, w - 46), F.clamp(b[1] - 19, 18, h - 16)],
          letters[cable] + node + " strip",
          "#e0d4ff",
          "#352a49",
          78,
        );
    }
    if (hint) {
      const pos = map(hint);
      circle(c, pos, 9, null, plum, 2);
      circle(c, pos, 3, plum, null);
      if (!small)
        label(
          c,
          [F.clamp(pos[0], 47, w - 47), F.clamp(pos[1] - 24, 18, h - 17)],
          "Check here",
          "#ede3ff",
          "#34274b",
          80,
        );
    }
    const pins = [],
      locations =
        v.video && doc.fixture
          ? view(size, s.extent, photo, doc.fixture).screen
          : map;
    for (let k = -1; k < row.length; k++) {
      const hub = k < 0,
        i = hub ? 0 : k;
      const pt =
        hub && !v.video
          ? [0, 1].map((j) => F.mean(row.map((a) => a[0][j])))
          : row[i][hub ? 0 : 15];
      const p = locations(pt);
      pins.push({ center: p, index: k });
      if (!v.video && hub)
        for (const lead of screen) path(c, [p, lead[0]], "#739b9d", 1.6);
      plug(
        c,
        p,
        program.turns[tick][i][hub ? 0 : 1],
        i === selected || hub,
        k === s.handle,
        small,
        hub,
        v.video,
      );
      const x = p[0] + (hub ? -1 : 1) * (small ? 23 : 32);
      const loc = [
        F.clamp(x, hub ? 20 : 14, w - 14),
        F.clamp(p[1], 13, h - 13),
      ];
      label(
        c,
        loc,
        row.length === 1 ? (hub ? "0" : "15") : hub ? "Hub" : letters[i],
        i === selected && !hub ? "#103933" : "#e0f0f3",
        i === selected && !hub ? teal : "#263e45ed",
        hub ? 34 : 21,
      );
    }
    if (s.showGap) {
      const a = map(pair.left),
        b = map(pair.right);
      path(c, [a, b], "#fff", 1.7, [3, 3]);
      for (const p of [a, b]) circle(c, p, 5, null, "white", 1.5);
      const mid = F.lerp(a, b, 0.5);
      const barriers = [
        ...screen.flat(),
        ...(y ? y.flat() : []),
        ...pins.map((p) => p.center),
      ];
      let best = -1,
        pos;
      for (const r of [39, 58, 81])
        for (let j = 0; j < 12; j++) {
          const angle = (2 * Math.PI * j) / 12;
          const q = [
            F.clamp(mid[0] + r * Math.cos(angle), 46, w - 46),
            F.clamp(mid[1] + r * Math.sin(angle), 39, h - 43),
          ];
          const clearance = Math.min(
            1,
            ...barriers.map((p) =>
              Math.hypot((p[0] - q[0]) / 55, (p[1] - q[1]) / 22),
            ),
          );
          const score = clearance - 0.002 * r;
          if (score > best) {
            best = score;
            pos = q;
          }
        }
      path(c, [mid, pos], "#d7e9ef", 1);
      label(c, pos, pair.mm.toFixed(1) + " mm", "#fff", "#274b54", 78);
    }
    if (selectedNode > 0 && selectedNode < 15) {
      const p = screen[selected][selectedNode];
      circle(c, p, 6, "#0f272c", "#fff", 1.8);
      circle(c, p, 2.7, teal);
      if (!hint && !small && !s.showGap && !s.ray)
        label(
          c,
          [F.clamp(p[0], 30, w - 30), F.clamp(p[1] - 21, 17, h - 17)],
          letters[selected] + selectedNode,
          "#e0f6f5",
          "#213c43",
          40,
        );
    }
    if (!v.video) {
      c.fillStyle = "#adc6c9";
      c.font = '11px "IBM Plex Mono",monospace';
      c.textBaseline = "top";
      c.textAlign = "left";
      c.fillText(
        s.edited ? "SIMULATED MOVE" : s.synthetic ? "SYNTHETIC" : "PLAN VIEW",
        16,
        13,
      );
      c.textAlign = "right";
      c.fillText("t = " + (tick * 0.25).toFixed(2) + " s", w - 16, 13);
    }
    c.restore();
    return { pins, points: screen, v };
  }
  function timeline(canvas, b, tick) {
    const size = start(canvas);
    if (!size) return;
    const { c, w, h } = size;
    const measured = b.error.length > 0;
    const a = measured ? b.error : b.deform.map((q) => 100 * q),
      top = Math.max(0.01, ...a.slice(2));
    const y0 = h - 5,
      y1 = 22,
      at = (i) => (w * i) / (a.length - 1),
      height = (d) => y0 - (y0 - y1) * Math.min(d / top, 1);
    c.fillStyle = "#eff4f4";
    c.fillRect(0, y1, at(2), y0 - y1);
    const lineValues = a.map((v, i) => [at(i), height(v)]);
    c.beginPath();
    c.moveTo(0, y0);
    for (const p of lineValues) c.lineTo(...p);
    c.lineTo(w, y0);
    c.fill();
    path(c, lineValues, "#27827d", 1.6);
    c.strokeStyle = "#1d4952";
    c.lineWidth = 1.25;
    line(c, [at(tick), y1 - 3], [at(tick), y0]);
    circle(c, lineValues[tick], 3.9, "#146967", "#fff", 1.3);
    c.font = '12px "IBM Plex Sans",sans-serif';
    c.fillStyle = "#3f595d";
    c.textAlign = "left";
    c.textBaseline = "top";
    c.fillText(
      measured ? "Mean error at tick" : "Largest strain at tick",
      0,
      0,
    );
    c.textAlign = "right";
    c.fillText(
      tick < 2 ? "Initial pose" : a[tick].toFixed(2) + (measured ? " mm" : "%"),
      w,
      0,
    );
  }
  Object.assign(F, { draw, bounds, view, timeline });
})(globalThis);
