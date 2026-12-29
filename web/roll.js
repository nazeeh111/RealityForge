// Exact pairwise maxima for a shared roll. The query threshold is found
// by the monotone bisection in docs/roll.md. No recording enters this file.
(function (F) {
  "use strict";
  const { check, sub, add, norm, unit, mul, cross, dot } = F;
  function harmonic(t, pose, id, target) {
    const branch = t.chains.slice(1).find((a) => a.slice(1).includes(id));
    const delta = mul(sub(pose[id], target), 1000);
    if (!branch) return { a: 0, b: 0, c: dot(delta, delta), s: [0, 0, 0] };
    const j = branch[0],
      tangent = sub(pose[j + 1], pose[j - 1]);
    check(norm(tangent) > 1e-9, "No centered tangent at the branch.");
    const w = unit(tangent),
      s = cross(w, mul(sub(pose[id], pose[j]), 1000)),
      r = cross(s, w),
      z = sub(delta, r);
    return { c: dot(z, z) + dot(r, r), a: 2 * dot(z, r), b: 2 * dot(z, s), s };
  }
  function peak(a, b, c, lo, hi) {
    const phi = Math.atan2(b, a);
    return (
      c +
      (phi >= lo && phi <= hi
        ? Math.hypot(a, b)
        : Math.max(
            a * Math.cos(lo) + b * Math.sin(lo),
            a * Math.cos(hi) + b * Math.sin(hi),
          ))
    );
  }
  function rollDesign(curves, start, radius, half, eps) {
    const n = curves.length;
    check(
      n > 0 && n <= 900 && half > 0 && half < Math.PI / 2 && eps >= 0,
      "Use 1–900 future shutter times and a roll range below 90°.",
    );
    // Store only interior peaks that could occur within the full interval.
    const vertices = new Uint16Array(n * n),
      angles = new Float64Array(n * n),
      values = new Float64Array(n * n);
    let count = 0;
    for (let i = 0; i < n; i++) {
      const p = curves[i];
      for (const q of curves) {
        const a = p.a - q.a,
          b = p.b - q.b;
        if (a <= 0) continue;
        const theta = Math.atan2(b, a);
        if (Math.abs(theta) >= half) continue;
        vertices[count] = i;
        angles[count] = theta;
        values[count++] = p.c - q.c + Math.hypot(a, b);
      }
    }
    function cost(z) {
      const c = Math.cos(z),
        s = Math.sin(z);
      return curves.map((r) => r.c + r.a * c + r.b * s);
    }
    function robust(lo, hi, forced = null) {
      const l = cost(lo),
        r = cost(hi),
        l0 = Math.min(...l),
        r0 = Math.min(...r);
      const worst = l.map((v, i) => Math.max(v - l0, r[i] - r0));
      for (let k = 0; k < count; k++)
        if (angles[k] > lo && angles[k] < hi)
          worst[vertices[k]] = Math.max(worst[vertices[k]], values[k]);
      const i = forced ?? worst.indexOf(Math.min(...worst));
      return { index: start + i, bound_mm2: worst[i], interval: [lo, hi] };
    }
    const a = cost(0),
      nominal = robust(-half, half, a.indexOf(Math.min(...a))),
      guard = robust(-half, half);
    delete nominal.interval;
    const out = {
      nominal,
      guard,
      sign: null,
      optimized: null,
      half_angle: half,
      error_mm: eps,
      radius_mm: radius,
      precision_mm2: 0,
    };
    const max = radius * Math.sin(half);
    if (eps >= max) return out;
    const pair = (q) => {
      const low = robust(-half, Math.asin(Math.min(max, q + eps) / radius)),
        high = robust(Math.asin(Math.max(-max, q - eps) / radius), half);
      return {
        threshold_mm: q,
        low,
        high,
        bound_mm2: Math.max(low.bound_mm2, high.bound_mm2),
      };
    };
    out.sign = pair(0);
    let best = out.sign,
      lo = eps - max,
      hi = max - eps;
    for (let j = 0; j < 20; j++) {
      const mid = (lo + hi) / 2,
        p = pair(mid);
      if (p.bound_mm2 < best.bound_mm2) best = p;
      if (p.low.bound_mm2 > p.high.bound_mm2) hi = mid;
      else lo = mid;
    }
    if (best.bound_mm2 < guard.bound_mm2) out.optimized = best;
    const rate = 2 * Math.max(...curves.map((p) => Math.hypot(p.a, p.b)));
    out.precision_mm2 = (rate * (hi - lo)) / (radius * Math.cos(half));
    return out;
  }
  function rollCamera(d, x, id) {
    const t = d.trial,
      shot = F.schedule(t, x, id),
      k = shot.from;
    check(
      F.isBeam(d) &&
        d.config.transport !== "translate" &&
        t.chains.slice(1).some((a) => a.slice(1).includes(id)),
      "Choose a rotating side arm.",
    );
    check(
      k >= 3 &&
        k < t.driver.length &&
        t.driver.length - k <= 900 &&
        k * t.dt >= 0.5 - t.dt / 2 - 1e-9,
      "Use 0.5 seconds of motion and at most 900 later samples.",
    );
    const curves = x.slice(k).map((p) => harmonic(t, p, id, shot.goal));
    const j = k - 1,
      s = harmonic(t, x[j], id, shot.goal).s,
      radius = norm(s);
    return {
      format: "realityforge.roll-camera/1",
      dt_s: t.dt,
      label: d.label,
      policy: {
        start: k,
        goal: shot.goal,
        vertex: id,
        query: {
          frame: j,
          axis: radius > 1e-9 ? unit(s) : [0, 0, 0],
          origin: x[j][id],
        },
        ...rollDesign(
          curves,
          k,
          radius > 1e-9 ? radius : 0,
          (d.half_angle_deg * Math.PI) / 180,
          d.reading_bound_mm,
        ),
      },
    };
  }
  function beamActions(doc, c, id) {
    const t = doc.trial,
      target = add(t.start[1][id], [0, 0, c.goal / 1000]);
    check(!t.driver[1][id][0], "Choose a free landmark for placement.");
    const short = {
      ...doc,
      trial: { ...t, driver: t.driver.slice(0, 3) },
      observation: undefined,
    };
    const offsets = [[0, 0, 0]];
    for (const u of [-90, -45, 45, 90])
      offsets.push([u, 0, 0], [0, u, 0], [0, 0, u]);
    for (const u of [-60, 60])
      for (const v of [-60, 60]) offsets.push([u, 0, v], [0, u, v]);
    const ranked = [];
    for (const [x, y, z] of offsets) {
      const cfg = {
        ...c,
        program: "reset",
        profile: "ramp",
        start: 0,
        duration: 0.6,
        x,
        y,
        z,
      };
      try {
        const model = F.experiment(short, cfg);
        const group = F.replay(model),
          pose = group.mean[2];
        if (group.trace[2][3] > 0.15) continue;
        const curve = harmonic(t, pose, id, target),
          h = cfg.member === "translate" ? 0 : (cfg.angleRange * Math.PI) / 180;
        const worst = Math.sqrt(
          Math.max(0, peak(curve.a, curve.b, curve.c, -h, h)),
        );
        ranked.push({
          settings: cfg,
          offset: [x, y, z],
          worst,
          nominal: norm(sub(pose[id], target)) * 1000,
          peak: group.trace[2][3],
        });
      } catch (e) {
        if (!/Degenerate configuration/.test(e.message)) throw e;
      }
    }
    ranked.sort((a, b) => a.worst - b.worst);
    return { target, ranked, count: offsets.length };
  }
  Object.assign(F, { rollCamera, rollDesign, beamActions });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
