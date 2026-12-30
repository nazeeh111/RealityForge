// Plan a single manual observation using a supplied program and its
// calibration weights. The planner has no access to footage or outcomes.
// This is a design calculation for a known action, not an online selector.
(function (root) {
  "use strict";
  const K = root.RF_TABLE;
  const sites = [4, 8, 11],
    targets = [2, 3, 5, 6, 7, 9, 10, 12, 13];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  const effective = (w) => 1 / K.sum(w.map((z) => z * z));
  function average(paths, w) {
    return paths[0].map((q, t) => [
      q[0].map((p, j) => {
        if (j === 0 || j === 15 || t < 2) return p.slice();
        let x = 0,
          y = 0;
        paths.forEach((a, i) => {
          x += a[t][0][j][0] * w[i];
          y += a[t][0][j][1] * w[i];
        });
        return [x, y];
      }),
    ]);
  }
  function arm(paths, w, t, j, center) {
    const x = center[t][0],
      delta = K.diff(x[j + 1], x[j - 1]),
      norm = Math.hypot(...delta);
    if (norm < 1e-7) return null;
    const normal = [-delta[1] / norm, delta[0] / norm],
      p = x[j];
    const offset = paths.map((a) => 1000 * dot(K.diff(a[t][0][j], p), normal));
    const coeff = w.map((v, i) => v * offset[i]);
    return {
      node: j,
      tick: t,
      normal,
      center: p,
      coeff,
      offset,
      variance: K.sum(offset.map((v, i) => coeff[i] * v)),
    };
  }
  function rank(paths, w, first, sigma) {
    const m = paths.length,
      ticks = paths[0].length;
    K.check(
      ticks > first + 1 &&
        m === w.length &&
        w.every((x) => x > 0) &&
        Math.abs(K.sum(w) - 1) < 1e-7 &&
        Number.isFinite(sigma) &&
        sigma >= 1,
      "Missing model alternatives.",
    );
    const center = average(paths, w);
    const gram = new Float64Array(m * m);
    let best = null,
      total = 0;
    // Accumulate future cross-products in reverse order. Score before
    // adding the current tick. Never credit a correction at acquisition.
    for (let t = ticks - 1; t >= first; t--) {
      if (t + 1 < ticks)
        for (const j of sites) {
          const a = arm(paths, w, t, j, center);
          if (!a || a.offset.some((x) => Math.abs(x) > K.rulerLimit)) continue;
          let sum = 0;
          for (let i = 0; i < m; i++) {
            let z = 0;
            for (let k = 0; k <= i; k++)
              z += gram[i * m + k] * a.coeff[k] * (i === k ? 1 : 2);
            sum += a.coeff[i] * z;
          }
          const gain = Math.max(0, sum / (a.variance + sigma * sigma));
          if (
            !best ||
            gain > best.gain + 1e-9 ||
            (Math.abs(gain - best.gain) <= 1e-9 &&
              (t < best.tick || (t === best.tick && j < best.node)))
          )
            best = { ...a, gain };
        }
      for (const j of targets) {
        const dx = paths.map(
          (a) => 1000 * (a[t][0][j][0] - center[t][0][j][0]),
        );
        const dy = paths.map(
          (a) => 1000 * (a[t][0][j][1] - center[t][0][j][1]),
        );
        for (let i = 0; i < m; i++) {
          total += w[i] * (dx[i] * dx[i] + dy[i] * dy[i]);
          for (let k = 0; k <= i; k++)
            gram[i * m + k] += dx[i] * dx[k] + dy[i] * dy[k];
        }
      }
    }
    K.check(
      best && total > 1e-9 && best.gain > 1e-9,
      "No informative reading fits the ±" +
        K.rulerLimit +
        " mm ruler. Check the scale and try a different motion.",
    );
    const den = targets.length * (ticks - first);
    return {
      best,
      center,
      paths,
      w,
      sigma,
      effective: effective(w),
      rms: Math.sqrt(total / den),
      expected: Math.sqrt(Math.max(0, total - best.gain) / den),
    };
  }
  function plan(program, fit, ppm, run) {
    K.check(
      fit?.ranked?.length === 24 &&
        program.start[0].length === 1 &&
        fit.through === 12,
      "Fit a single cable first.",
    );
    const paths = fit.ranked.map((x) => run({ ...program, law: x.law }).output);
    const sigma = Math.max(4, 2000 / ppm); // millimetres or two pixels
    const result = rank(
      paths,
      fit.ranked.map((r) => r.weight),
      fit.through + 1,
      sigma,
    );
    const original = run(program).output;
    result.center.splice(
      0,
      fit.through + 1,
      ...original.slice(0, fit.through + 1),
    );
    return result;
  }
  function update(q, mm) {
    const { best: b, w, sigma, paths } = q;
    K.check(
      Number.isFinite(mm) && Math.abs(mm) <= K.rulerLimit,
      "Use an offset within " + K.rulerLimit + " mm of the ruler center.",
    );
    const misses = b.offset.map((v) => Math.abs(mm - v)),
      nearest = Math.min(...misses);
    const incompatible = nearest > 3 * sigma;
    const logs = misses.map((d, i) => Math.log(w[i]) - 0.5 * (d / sigma) ** 2);
    const top = Math.max(...logs),
      scores = logs.map((v) => Math.exp(v - top)),
      z = K.sum(scores);
    const weights = incompatible ? w.slice() : scores.map((x) => x / z);
    const posterior = incompatible ? q.center : average(paths, weights);
    const response = q.center
      .slice(0, b.tick + 1)
      .concat(posterior.slice(b.tick + 1));
    let maximum = { mm: 0, tick: b.tick + 1, node: 8 };
    for (let t = b.tick + 1; t < response.length; t++)
      for (const j of targets) {
        const d = 1000 * K.dist(q.center[t][0][j], response[t][0][j]);
        if (d > maximum.mm) maximum = { mm: d, tick: t, node: j };
      }
    const info = {
      tick: b.tick,
      node: b.node,
      mm,
      normal: b.normal,
      center: b.center,
      nearest,
      sigma,
      incompatible,
      weights,
      effective: effective(weights),
      maximum,
    };
    return { response, info };
  }
  function project(v, question, click) {
    const { center, normal } = question;
    const p = v.screen(center),
      q = v.screen(K.plus(center, normal, 0.001));
    const u = K.diff(q, p),
      d = K.diff(click, p);
    const z = dot(d, u) / dot(u, u);
    K.check(
      Number.isFinite(z) && K.dist(d, [u[0] * z, u[1] * z]) < 14,
      "Click closer to the violet line at the cable crossing.",
    );
    return v.metric
      ? 1000 * dot(K.diff(v.metric(click), question.center), question.normal)
      : z;
  }
  function mark(v, b, mm) {
    const a = v.screen(b.center),
      n = K.diff(v.screen(K.plus(b.center, b.normal, mm * 0.001)), a);
    return K.plus(a, n);
  }
  Object.assign(K, {
    measurement: { sites, targets, rank, plan, update, project, mark },
  });
})(globalThis);
