// A local software 3D view. The scene is reprojected from metric vertices
// on every orbit and scrub. Painter-sorted surfaces use world depth.
(function (F) {
  "use strict";
  const { add, sub, mul, unit, norm, cross, dot, clip, indices, pair } = F;
  const color = (a, l = 1) =>
    "rgb(" + a.map((x) => clip(Math.round(x * l), 0, 255)).join(",") + ")";
  const tau = 2 * Math.PI;
  class RigView {
    constructor(canvas, change) {
      this.el = canvas;
      this.ctx = canvas.getContext("2d");
      this.change = change;
      this.points = [];
      this.drag = null;
      this.over = -1;
      this.home();
      this.observer = new ResizeObserver(() => this.draw());
      this.observer.observe(canvas);
      canvas.onpointerdown = (e) => this.down(e);
      canvas.onpointermove = (e) => this.move(e);
      canvas.onpointerup = (e) => this.up(e);
      canvas.onpointercancel = () => {
        this.drag = null;
      };
      canvas.onpointerleave = () => {
        this.over = -1;
        if (!this.drag) this.draw();
      };
      canvas.onwheel = (e) => {
        e.preventDefault();
        this.zoomBy(Math.exp(-e.deltaY * 0.0013));
      };
      canvas.addEventListener("wheel", () => {}, { passive: false });
      canvas.ondblclick = () => {
        this.home();
        this.draw();
      };
      canvas.onkeydown = (e) => {
        if (e.key === "Home") this.home();
        else if (e.key.toLowerCase() === "f") this.home();
        else if (e.key === "ArrowLeft") this.yaw -= 0.12;
        else if (e.key === "ArrowRight") this.yaw += 0.12;
        else if (e.key === "ArrowUp")
          this.pitch = clip(this.pitch + 0.09, -1.4, 1.57);
        else if (e.key === "ArrowDown")
          this.pitch = clip(this.pitch - 0.09, -1.4, 1.57);
        else return;
        e.preventDefault();
        this.draw();
      };
    }
    home(view = "3d") {
      this.yaw = (this.bearing || 0) + (view === "3d" ? 0.32 : 0);
      this.pitch = view === "top" ? Math.PI / 2 : view === "front" ? 0 : 0.44;
      this.zoom = 1;
      this.pan = [0, 0];
      this.fitBounds = null;
    }
    fit(t, xyz, goal = null) {
      // Frame the forecast and optional static goal. Never crop a
      // prediction to conceal its errors. The camera stays put on edits.
      const low = [Infinity, Infinity, Infinity],
        high = low.map(() => -Infinity);
      for (const p of goal ? [...xyz, goal] : xyz)
        for (const pt of p)
          for (let i = 0; i < 3; i++) {
            low[i] = Math.min(low[i], pt[i]);
            high[i] = Math.max(high[i], pt[i]);
          }
      this.center = mul(add(low, high), 0.5);
      const a = t.start[1],
        v = sub(a[t.frame[1]], a[t.frame[0]]);
      this.bearing = Math.atan2(v[1], v[0]);
      this.span = Math.max(0.13, norm(sub(high, low)));
      this.bottom = low[2] - 0.12 * this.span;
      this.home();
      this.viewbox = xyz;
      this.goalPose = goal;
      this.fixture = t;
      this.fitBounds = null;
    }
    zoomBy(k) {
      this.zoom = clip(this.zoom * k, 0.25, 7);
      this.draw();
    }
    mouse(e) {
      const r = this.el.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    }
    nearest(p) {
      let id = -1,
        d = 20;
      this.points.forEach((q, i) => {
        const l = Math.hypot(q[0] - p[0], q[1] - p[1]);
        if (l < d) {
          d = l;
          id = i;
        }
      });
      return id;
    }
    down(e) {
      if (!this.scene || this.drag) return;
      this.el.setPointerCapture(e.pointerId);
      const p = this.mouse(e),
        hit = this.nearest(p);
      this.drag = {
        p,
        hit,
        yaw: this.yaw,
        pitch: this.pitch,
        pan: this.pan.slice(),
        panMode: e.shiftKey || e.button === 1,
        delta: [0, 0, 0],
      };
      this.el.style.cursor = "grabbing";
    }
    move(e) {
      if (!this.scene) return;
      const p = this.mouse(e),
        d = this.drag;
      if (!d) {
        const i = this.nearest(p);
        this.el.style.cursor = i < 0 ? "grab" : "pointer";
        if (i !== this.over) {
          this.over = i;
          this.draw();
        }
        return;
      }
      const [dx, dy] = sub(p, d.p);
      d.moved = d.moved || Math.hypot(dx, dy) > 4;
      if (!d.moved) return;
      if (d.panMode) this.pan = add(d.pan, [dx, dy]);
      else if (
        d.hit >= 0 &&
        this.scene.edit &&
        this.scene.driven.includes(d.hit)
      ) {
        d.delta = add(
          mul(this.right, dx / this.scale),
          mul(this.up, -dy / this.scale),
        );
        d.delta = d.delta.map((x) => clip(x, -0.18, 0.18));
        d.edit = true;
      } else {
        this.yaw = d.yaw - dx * 0.007;
        this.pitch = clip(d.pitch + dy * 0.006, -1.46, 1.57079);
      }
      this.draw();
    }
    up(e) {
      const d = this.drag;
      if (!d) return;
      this.drag = null;
      this.el.style.cursor = "grab";
      if (!d.moved && d.hit >= 0) this.change("pick", d.hit);
      if (d.edit) this.change("drag", d.hit, d.delta);
      this.draw();
    }
    camera() {
      const [a, b] = [this.yaw, this.pitch],
        c = Math.cos(a),
        s = Math.sin(a);
      this.right = [c, s, 0];
      this.up = [-s * Math.sin(b), c * Math.sin(b), Math.cos(b)];
      this.forward = cross(this.up, this.right);
      this.dist = this.span * 2.7;
      if (!this.fitBounds) {
        const limit = [Infinity, -Infinity, Infinity, -Infinity];
        const extend = (v) => {
          const p = sub(v, this.center),
            f =
              this.dist /
              Math.max(this.dist * 0.12, this.dist + dot(p, this.forward));
          const x = dot(p, this.right) * f,
            y = -dot(p, this.up) * f;
          limit[0] = Math.min(limit[0], x);
          limit[1] = Math.max(limit[1], x);
          limit[2] = Math.min(limit[2], y);
          limit[3] = Math.max(limit[3], y);
        };
        for (const [j, frame] of this.viewbox.entries())
          for (const [i, pt] of frame.entries()) {
            extend(pt);
            if (this.fixture.driver[j][i][0])
              extend(add(pt, [0, 0, 0.095 * this.span]));
          }
        if (this.goalPose) this.goalPose.forEach(extend);
        this.fitBounds = limit;
      }
      const [l, r, t, bottom] = this.fitBounds;
      const top = this.W > 450 ? 75 : 55,
        foot = this.W > 450 ? 65 : 54;
      this.scale =
        Math.min(
          (this.W - Math.min(this.W * 0.17, 106)) /
            Math.max(0.1 * this.span, r - l),
          (this.H - top - foot) / Math.max(0.1 * this.span, bottom - t),
        ) * this.zoom;
      this.cx = this.W / 2 - (this.scale * (l + r)) / 2;
      this.cy = (this.H + top - foot) / 2 - (this.scale * (t + bottom)) / 2;
    }
    px(v) {
      const p = sub(v, this.center),
        depth = dot(p, this.forward);
      const f =
        (this.scale * this.dist) /
        Math.max(this.dist * 0.12, this.dist + depth);
      return [
        this.cx + this.pan[0] + dot(p, this.right) * f,
        this.cy + this.pan[1] - dot(p, this.up) * f,
        depth,
        f,
      ];
    }
    line(a, b, col, w = 1, dashes = null) {
      const c = this.ctx;
      c.beginPath();
      c.moveTo(a[0], a[1]);
      c.lineTo(b[0], b[1]);
      c.strokeStyle = col;
      c.lineWidth = w;
      if (dashes) c.setLineDash(dashes);
      c.stroke();
      if (dashes) c.setLineDash([]);
    }
    circle(p, r, fill, stroke, width = 1) {
      const c = this.ctx;
      c.beginPath();
      c.arc(p[0], p[1], r, 0, tau);
      if (fill) {
        c.fillStyle = fill;
        c.fill();
      }
      if (stroke) {
        c.lineWidth = width;
        c.strokeStyle = stroke;
        c.stroke();
      }
    }
    polygon(points, fill, stroke) {
      const c = this.ctx;
      c.beginPath();
      c.moveTo(points[0][0], points[0][1]);
      for (const p of points.slice(1)) c.lineTo(p[0], p[1]);
      c.closePath();
      c.fillStyle = fill;
      c.fill();
      if (stroke) {
        c.strokeStyle = stroke;
        c.lineWidth = 0.7;
        c.stroke();
      }
    }
    grid(level, physical) {
      const c = this.ctx;
      const s = this.span;
      const spacing =
        [
          0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10,
        ].find((x) => x * this.scale > 33) || 10;
      const x0 = Math.round(this.center[0] / spacing),
        y0 = Math.round(this.center[1] / spacing);
      const m = Math.min(
        70,
        Math.ceil((Math.max(this.W, this.H) / (spacing * this.scale)) * 1.7) +
          5,
      );
      const at = (i, j) =>
        this.px([(x0 + i) * spacing, (y0 + j) * spacing, level]);
      c.save();
      if (physical)
        this.polygon([at(-m, -m), at(m, -m), at(m, m), at(-m, m)], "#e4eeef");
      for (let i = -m; i <= m; i++) {
        const a = at(-m, i),
          b = at(m, i),
          d = at(i, -m),
          e = at(i, m);
        const col = physical ? "#acbec0" : "#d8e1e4";
        c.globalAlpha = (y0 + i) % 5 === 0 ? 0.82 : 0.54;
        this.line(a, b, col, 0.8);
        c.globalAlpha = (x0 + i) % 5 === 0 ? 0.82 : 0.54;
        this.line(d, e, col, 0.8);
      }
      c.restore();
      if (!physical && Math.abs(this.pitch) < 0.1) return;
      // A soft projection of the actual shape grounds the height reference.
      if (this.scene.show.pred)
        for (const [i, j] of this.scene.links) {
          const shadow = (v) =>
            this.px([
              v[0] + 0.06 * (v[2] - level),
              v[1] + 0.09 * (v[2] - level),
              level,
            ]);
          const a = shadow(this.scene.pose[i]),
            b = shadow(this.scene.pose[j]);
          for (const w of [16, 10, 5])
            this.line(a, b, "rgba(58,83,91,.033)", w);
        }
    }
    tube(a, b, r, colors) {
      const dx = b[0] - a[0],
        dy = b[1] - a[1],
        len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len,
        ny = dx / len;
      const g = this.ctx.createLinearGradient(
        a[0] - r * nx,
        a[1] - r * ny,
        a[0] + r * nx,
        a[1] + r * ny,
      );
      const shade = ny > 0 ? colors : colors.slice().reverse();
      shade.forEach((v, i) => g.addColorStop(i / (shade.length - 1), v));
      this.line(a, b, g, r * 2);
      if (r > 3)
        this.line(
          [a[0] - 0.38 * r * nx, a[1] - 0.38 * r * ny],
          [b[0] - 0.38 * r * nx, b[1] - 0.38 * r * ny],
          "rgba(255,255,255,.23)",
          0.8,
        );
    }
    bead(p, r, colors) {
      const g = this.ctx.createRadialGradient(
        p[0] - 0.35 * r,
        p[1] - 0.48 * r,
        0.03 * r,
        p[0],
        p[1],
        r,
      );
      colors.forEach((v, i) => g.addColorStop(i / (colors.length - 1), v));
      this.circle(p, r, g, "rgba(33,53,54,.4)", 0.5);
    }
    queue(z, draw) {
      this.parts.push([z, draw]);
    }
    block(center, sizes, material, rot) {
      const ux = [Math.cos(rot), Math.sin(rot), 0],
        uy = [-ux[1], ux[0], 0],
        uz = [0, 0, 1];
      const base = [ux, uy, uz],
        vec = base.map((v, i) => mul(v, sizes[i] / 2));
      for (let k = 0; k < 3; k++)
        for (const sign of [-1, 1]) {
          if (dot(this.forward, base[k]) * sign > 0.001) continue;
          const mid = add(center, mul(vec[k], sign)),
            v1 = vec[(k + 1) % 3],
            v2 = vec[(k + 2) % 3];
          const plane = [
            [1, 1],
            [-1, 1],
            [-1, -1],
            [1, -1],
          ].map(([a, b]) => this.px(add(add(mid, mul(v1, a)), mul(v2, b))));
          const shade = [0.76, 0.94, 1.12][k] * (sign === 1 ? 1.01 : 1);
          this.queue(this.px(mid)[2], () =>
            this.polygon(
              plane,
              color(material, shade),
              color(material, shade * 0.74),
            ),
          );
        }
    }
    clamp(v, side, s) {
      const rot = this.bearing,
        rgt = [Math.cos(rot), Math.sin(rot), 0];
      const point = (a, h) => add(add(v, mul(rgt, a * s)), [0, 0, h * s]);
      const box = (a, h, w, d, l, c) =>
        this.block(point(a, h), [w * s, d * s, l * s], c, rot);
      // Sectioned metal collet, backing spring, two jaws and a top shoulder.
      box(0, 0.078, 0.042, 0.05, 0.095, [152, 164, 172]);
      box(0, 0.134, 0.054, 0.06, 0.03, [75, 86, 94]);
      box(0, 0.145, 0.058, 0.063, 0.009, [191, 202, 207]);
      box(0, 0.077, 0.044, 0.052, 0.011, [95, 111, 117]);
      box(0, 0.046, 0.078, 0.056, 0.028, [191, 201, 207]);
      for (const j of [-1, 1]) {
        box(j * 0.025, 0.012, 0.018, 0.045, 0.052, [111, 126, 137]);
        box(j * 0.014, 0.004, 0.007, 0.042, 0.035, [55, 69, 74]);
        const p = this.px(
          add(point(j * 0.025, 0.025), mul([-rgt[1], rgt[0], 0], -0.023 * s)),
        );
        this.queue(p[2] - 0.001, () =>
          this.bead(p, Math.max(1.1, 0.004 * s * p[3]), [
            "#f6fbff",
            "#a8b6bf",
            "#4c5a65",
          ]),
        );
      }
    }
    tag(p, label, ink, dx, dy) {
      const c = this.ctx;
      c.font = '500 11px "IBM Plex Mono",monospace';
      const w = c.measureText(label).width + 14;
      // Avoid covering the observed or predicted path, especially when
      // a moving grip has visible cable on both sides of it.
      const options = [
        [dx, dy],
        [dx, -dy - 21],
        [dx < 0 ? 30 : -w - 30, dy],
        [dx < 0 ? 30 : -w - 30, -dy - 21],
        [-w * 0.5, -58],
        [-w * 0.5, 34],
        [dx, dy - 32],
        [dx, dy + 34],
      ];
      let x = 0,
        y = 0,
        best = Infinity;
      for (const [cx, cy] of options) {
        const left = clip(p[0] + cx, 6, Math.max(6, this.W - w - 6)),
          top = clip(p[1] + cy, 8, Math.max(8, this.H - 29));
        const overlap = this.labels.some(
          ([a, b, r, s]) =>
            a < left + w + 4 && r > left - 4 && b < top + 25 && s > top - 4,
        );
        const covered = this.protected.reduce(
          (hits, v) =>
            hits +
            Number(
              v[0] > left - 8 &&
                v[0] < left + w + 8 &&
                v[1] > top - 8 &&
                v[1] < top + 29,
            ),
          0,
        );
        const penalty = covered + 20 * Number(overlap) + 5 * Number(top < 48);
        if (penalty < best) {
          best = penalty;
          x = left;
          y = top;
        }
        if (best === 0) break;
      }
      this.labels.push([x, y, x + w, y + 21]);
      const anchor = [clip(p[0], x, x + w), clip(p[1], y, y + 21)];
      this.line(p, anchor, ink, 0.85);
      c.beginPath();
      c.roundRect(x, y, w, 21, 4);
      c.fillStyle = "rgba(255,255,255,.96)";
      c.fill();
      c.strokeStyle = "#d3dfe2";
      c.lineWidth = 1;
      c.stroke();
      c.fillStyle = ink;
      c.fillText(label, x + 7, y + 14);
    }
    compass() {
      const c = this.ctx,
        o = [35, this.H - 43],
        s = 18;
      c.font = '500 10px "IBM Plex Mono",monospace';
      for (const i of [0, 1, 2]) {
        const ax = [this.right[i], -this.up[i]];
        const p = add(o, mul(ax, s));
        this.line(o, p, ["#9b5148", "#498471", "#4673a8"][i], 1.6);
        const z = add(o, mul(ax, s + 8));
        if (norm(ax) > 0.35) {
          c.fillStyle = "#4a6165";
          c.fillText("XYZ"[i], z[0] - 3, z[1] + 3);
        }
      }
      this.circle(o, 2.5, "#60757a");
      const bar =
        [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5].find(
          (x) => x * this.scale >= 42,
        ) || 5;
      const x = this.W - 22,
        y = this.H - 24,
        w = bar * this.scale;
      this.line([x - w, y], [x, y], "#586c71");
      for (const i of [x - w, x]) this.line([i, y - 3], [i, y + 3], "#586c71");
      c.fillStyle = "#566970";
      c.textAlign = "right";
      c.fillText(Math.round(bar * 1000) + " mm", x, y - 7);
      c.textAlign = "left";
    }
    draw() {
      if (!this.scene || !this.center) return;
      const s = this.scene,
        c = this.ctx,
        el = this.el,
        ratio = Math.min(2, window.devicePixelRatio || 1);
      const w = (this.W = el.clientWidth),
        h = (this.H = el.clientHeight);
      if (!w || !h) return;
      if (
        el.width !== Math.round(w * ratio) ||
        el.height !== Math.round(h * ratio)
      ) {
        el.width = Math.round(w * ratio);
        el.height = Math.round(h * ratio);
      }
      c.setTransform(ratio, 0, 0, ratio, 0, 0);
      c.fillStyle = "#f6f9f9";
      c.fillRect(0, 0, w, h);
      c.lineCap = c.lineJoin = "round";
      this.camera();
      this.parts = [];
      const main = s.pose.map((p) => this.px(p)),
        real = s.ref?.map((p) => this.px(p));
      this.points = main.slice(0, s.count);
      this.labels = [];
      this.protected = [...main, ...(s.show.ref && real ? real : [])];
      for (const [a, b] of s.edges) {
        this.protected.push(pair(main, a, b));
        if (s.show.ref && real) this.protected.push(pair(real, a, b));
      }
      if (s.show.grid || s.floor > -999)
        this.grid(s.floor > -999 ? s.floor : this.bottom, s.floor > -999);
      if (s.ball[0] > 0) {
        const p = this.px(s.ball.slice(1)),
          r = s.ball[0] * p[3];
        this.queue(p[2], () =>
          this.bead(p, r, ["#f9fafbcc", "#c5d0d7c9", "#8d9eaacc", "#607981c9"]),
        );
      }
      if (s.trail) {
        for (let i = 1; i < s.trail.length; i++) {
          this.line(
            this.px(s.trail[i - 1]),
            this.px(s.trail[i]),
            "rgba(48,117,164,.5)",
            1.6,
          );
        }
      }
      if (s.show.ensemble)
        for (const points of s.ensemble) {
          const group = points.map((p) => this.px(p));
          for (const [a, b] of s.edges)
            this.line(group[a], group[b], "rgba(53,109,155,.36)", 2.3);
        }
      if (s.show.ensemble && s.arcs) {
        for (const arc of s.arcs) {
          const u = arc.map((v) => this.px(v));
          for (let i = 1; i < u.length; i++) {
            this.line(u[i - 1], u[i], "rgba(105,81,163,.25)", 6);
            this.line(u[i - 1], u[i], "#6951a3", 1.45);
          }
          for (const endpoint of [u[0], u.at(-1)])
            this.circle(endpoint, 3, "#f6f1ff", "#6951a3", 1.5);
        }
      }
      if (s.show.ref && real) {
        for (const [a, b] of s.edges)
          this.line(real[a], real[b], "#b47a25", 2.8, [4, 4]);
        for (const [i, p] of real.entries()) {
          if (!s.driven.includes(i))
            this.circle(p, 3.4, "#fff4df", "#a96813", 1.65);
          if (s.show.diff && norm(sub(s.pose[i], s.ref[i])) > 0.001)
            this.line(p, main[i], "#ba822e", 1.2);
        }
      }
      const teal = [
        "#063e49",
        "#0a707b",
        "#43a4a6",
        "#19838b",
        "#09606e",
        "#073b45",
      ];
      const radius = (p) =>
        s.inferredTube
          ? clip(s.radius * p[3], 1.6, 25)
          : clip(Math.max(s.radius * 1.65, this.span * 0.0065) * p[3], 2.3, 28);
      if (s.show.pred) {
        for (const [a, b] of s.links) {
          const p = main[a],
            q = main[b];
          const count = Math.max(
            1,
            Math.min(24, Math.ceil((Math.abs(p[2] - q[2]) * this.scale) / 8)),
          );
          for (let j = 0; j < count; j++) {
            const f = j / count,
              g = (j + 1) / count;
            const a = add(mul(p, 1 - f), mul(q, f)),
              b = add(mul(p, 1 - g), mul(q, g));
            this.queue((a[2] + b[2]) / 2, () =>
              this.tube(a, b, (radius(a) + radius(b)) * 0.5, teal),
            );
          }
        }
        for (const [i, p] of main.entries()) {
          const active = s.bits?.[i] & 14;
          const steel = ["#fff", "#d9e4e5", "#b0c1c4", "#687b83", "#2d4045"];
          const paint = active ? ["#ffead9", "#da6744", "#a03c1e"] : steel;
          if (i >= s.count) {
            if (s.show.nodes)
              this.queue(p[2] - 0.01, () =>
                this.circle(p, 3, "#fff", "#1b7788", 1.3),
              );
          } else if (s.inferredTube) {
            if (!s.driven.includes(i))
              this.queue(p[2], () => this.bead(p, radius(p) * 0.98, teal));
          } else if (!s.driven.includes(i)) {
            this.queue(p[2] - this.span * 0.014, () =>
              this.bead(
                p,
                radius(p) * (s.show.nodes ? 1.57 : 0.98),
                s.show.nodes ? paint : teal,
              ),
            );
          }
        }
      }
      // One fixture per contiguous group of driven landmarks.
      const group = [];
      for (const i of s.driven) {
        const last = group.at(-1);
        if (
          last &&
          last.at(-1) + 1 === i &&
          s.edges.some(([a, b]) => a === i - 1 && b === i)
        )
          last.push(i);
        else group.push([i]);
      }
      const span = this.span * 0.6;
      const grips = group.map((g) => pair(s.pose, g[0], g.at(-1)));
      if (s.show.clamps) grips.forEach((pt, i) => this.clamp(pt, i, span));
      this.parts.sort((a, b) => b[0] - a[0]);
      for (const [, fn] of this.parts) fn();
      if (s.inferredTube && s.show.nodes && s.show.pred) {
        for (const [i, p] of this.points.entries()) {
          if (!s.driven.includes(i))
            this.circle(
              p,
              3,
              s.bits?.[i] & 14 ? "#ea6b38" : "#087783",
              "#d6ffff",
              1.4,
            );
        }
      }
      if (s.relaxed) {
        const z = s.relaxed.map((v) => this.px(v));
        for (const [a, b] of s.edges)
          this.line(z[a], z[b], "#7658af", 2.6, [8, 3]);
        for (const p of z) this.circle(p, 2.5, "#eeeaff", "#6244a2", 1.25);
      }
      // Render tracked centers above the opaque model so close agreement is
      // still visible. Hollow centers remain distinguishable from generated ones.
      if (s.show.ref && real && s.show.nodes)
        for (const [i, p] of real.entries()) {
          if (!s.driven.includes(i))
            this.circle(p, 3.2, "#fff9ed", "#aa6d12", 1.7);
        }
      if (s.inferredPoint != null && s.show.nodes && s.show.pred) {
        const p = this.points[s.inferredPoint];
        const ring = [
          [0, 9],
          [9, 0],
          [0, -9],
          [-9, 0],
          [0, 9],
        ].map(([x, y]) => [p[0] + x, p[1] + y]);
        for (let k = 0; k < 4; k++) {
          this.line(ring[k], ring[k + 1], "#ffffff", 4.5);
          this.line(ring[k], ring[k + 1], "#6940a3", 2.1);
        }
      }
      if (s.show.clamps)
        grips.forEach((v, i) => {
          const p = this.px(add(v, [0, 0, 0.14 * span]));
          if (p[1] > 4 && w > 450)
            this.tag(
              p,
              "Grip " + String.fromCharCode(65 + i),
              "#43565e",
              i % 2 ? 33 : -84,
              p[1] < 92 ? 2 : -26,
            );
        });
      const sel = this.over >= 0 ? this.over : s.selected;
      if (sel >= 0 && this.points[sel]) {
        const p = this.points[sel];
        const ring = s.inferredTube ? 8 : radius(p) * 1.75 + 3;
        this.circle(p, ring, null, "#fff", 3.7);
        this.circle(p, ring, null, "#0d6573", 1.6);
        if (w > 350)
          this.tag(p, "P" + sel, "#105967", p[0] > w * 0.64 ? -64 : 26, 23);
      }
      if (s.sample) {
        const p = this.px(s.sample);
        this.circle(p, 10, null, "#fff", 5);
        this.circle(p, 10, null, "#7041ab", 2.8);
      }
      if (this.drag?.edit) {
        const p = this.px(add(s.pose[this.drag.hit], this.drag.delta));
        this.line(this.points[this.drag.hit], p, "#175968", 2, [4, 4]);
        this.circle(p, 9, "#fff", "#0c6875", 2);
      }
      if (s.target) {
        const p = this.px(s.target);
        this.circle(p, 9, null, "#2b67ac", 1.8);
        this.line([p[0] - 14, p[1]], [p[0] + 14, p[1]], "#2b67ac");
        this.line([p[0], p[1] - 14], [p[0], p[1] + 14], "#2b67ac");
      }
      this.compass();
    }
  }
  F.RigView = RigView;
})(window.Forge);
