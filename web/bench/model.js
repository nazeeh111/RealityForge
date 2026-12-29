// Six-channel bench model. Only the selected prefix samples enter fit().
// Authoritative units are N, N m and degrees. No outcome enters prediction.
(function (root) {
  "use strict";
  const rows = (n, fn) => Array.from({ length: n }, (_, j) => fn(j));
  const vec = (n) => new Float64Array(n);
  const dot = (x, y) => {
    let value = 0;
    for (let i = 0; i < x.length; i++) value += x[i] * y[i];
    return value;
  };
  function solve(matrix) {
    const n = matrix.length;
    const L = rows(n, () => vec(n));
    for (let i = 0; i < n; i++)
      for (let j = 0; j <= i; j++) {
        let val = matrix[i][j];
        for (let k = 0; k < j; k++) val -= L[i][k] * L[j][k];
        if (i === j && (!(val > 0) || !Number.isFinite(val)))
          throw new Error("Calibration is ill-conditioned.");
        L[i][j] = i === j ? Math.sqrt(val) : val / L[j][j];
      }
    return (rhs) => {
      const x = Float64Array.from(rhs);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < i; j++) x[i] -= L[i][j] * x[j];
        x[i] /= L[i][i];
      }
      for (let i = n - 1; i >= 0; i--) {
        for (let j = i + 1; j < n; j++) x[i] -= L[j][i] * x[j];
        x[i] /= L[i][i];
      }
      return x;
    };
  }
  const radii = [0.02, 0.07, 0.2, 0.45, 0.85];
  function command(angles, cutoff, gain) {
    if (!Number.isFinite(gain) || gain < 0.65 || gain > 1.15)
      throw new Error("Use a gain of 65–115%.");
    return angles.map((v, i) => {
      const h = Math.max(0, Math.min(1, (i - cutoff + 1) / 50));
      return v * (1 + (gain - 1) * h * h * (3 - 2 * h));
    });
  }
  function features(angles) {
    let prev = angles[0] / 45;
    const stops = vec(5);
    return angles.map((a) => {
      if (!Number.isFinite(a) || Math.abs(a) > 60)
        throw new Error("The drive exceeds the supported ±60° interval.");
      const s = a / 45,
        d = s - prev,
        v = d * 100,
        r = (a * Math.PI) / 180;
      prev = s;
      const x = [
        s,
        Math.abs(s),
        s * s,
        s * Math.abs(s),
        Math.sin(r),
        1 - Math.cos(r),
        v,
        Math.abs(v),
        Math.tanh(v / 0.1),
        s * v,
      ];
      for (let j = 0; j < 5; j++) {
        stops[j] = Math.max(-radii[j], Math.min(radii[j], stops[j] + d));
        x.push(stops[j] / radii[j]);
      }
      for (let j = 0; j < 5; j++) x.push(s * x[10 + j]);
      for (const sign of [-1, 1])
        for (const h of [0.15, 0.35, 0.55, 0.75, 0.9])
          x.push(Math.max(0, sign * s - h));
      for (let j = 0; j < 5; j++) x.push(Math.abs(x[10 + j]));
      x.push(1);
      return x;
    });
  }
  function evaluate(x, matrix) {
    return x.map((q) => {
      const out = vec(6);
      for (let j = 0; j < 36; j++)
        for (let c = 0; c < 6; c++) out[c] += q[j] * matrix[j][c];
      return out;
    });
  }
  function profiles(source, law, angles) {
    if (law === "phase") return source.phase;
    const x = features(angles);
    return source.laws[law].map((W) => evaluate(x, W));
  }
  function point(model, i, c) {
    const { group, ratio, noise } = model;
    const base = 0.5 * (group[2][i][c] + group[3][i][c]);
    const a =
      ((base - 0.5 * (group[0][i][c] + group[1][i][c])) * 0.5 * ratio) /
      noise[c];
    const b = ((group[2][i][c] - group[3][i][c]) * 0.5 * ratio) / noise[c];
    const g = vec(20);
    g[0] = a;
    g[1] = b;
    g[2 + 2 * c] = 0.22 * a;
    g[3 + 2 * c] = 0.22 * b;
    g[14 + c] = 1;
    return { base, g };
  }
  function fit(group, grams, noise, cutoff, indices, readings) {
    if (
      !Number.isFinite(grams) ||
      grams < 5 ||
      grams > 15 ||
      indices.length < 2 ||
      indices.length !== readings.length ||
      indices[0] !== 0 ||
      indices[1] !== 1 ||
      indices.some(
        (t, j) =>
          !Number.isInteger(t) || t >= cutoff || (j && t <= indices[j - 1]),
      ) ||
      noise.length !== 6 ||
      noise.some((x) => !(x > 0 && x < 1))
    )
      throw new Error("Invalid calibration readings.");
    const state = {
      group,
      grams,
      noise,
      indices,
      ratio: Math.max(1, grams / 5),
      cutoff,
    };
    const H = rows(20, () => vec(20));
    const rhs = vec(20);
    for (let j = 0; j < 14; j++) H[j][j] = 1;
    indices.forEach((i, k) => {
      for (let c = 0; c < 6; c++) {
        const { base, g } = point(state, i, c);
        const val = (readings[k][c] - base) / noise[c];
        if (!Number.isFinite(val)) throw new Error("Non-finite reading.");
        for (let j = 0; j < 20; j++) {
          if (!g[j]) continue;
          rhs[j] += val * g[j];
          for (let l = 0; l < 20; l++) H[j][l] += g[j] * g[l];
        }
      }
    });
    const inverse = solve(H);
    return { ...state, H, inverse, theta: inverse(rhs) };
  }
  function mix(model, p = model.theta) {
    return rows(6, (c) => {
      const a = 0.5 * model.ratio * (p[0] + 0.22 * p[2 + 2 * c]);
      const b = model.ratio * (p[1] + 0.22 * p[3 + 2 * c]);
      return [
        -a / 2,
        -a / 2,
        (1 + a + b) / 2,
        (1 + a - b) / 2,
        p[14 + c] * model.noise[c],
      ];
    });
  }
  function predict(model, p = model.theta) {
    const weights = mix(model, p),
      S = model.group;
    return rows(S[0].length, (i) =>
      weights.map(
        ([w, x, y, z, b], c) =>
          w * S[0][i][c] + x * S[1][i][c] + y * S[2][i][c] + z * S[3][i][c] + b,
      ),
    );
  }
  function compile(laws, law, model) {
    if (!Object.hasOwn(laws, law))
      throw new Error("The phase lookup only applies to the repeated command.");
    const W = laws[law],
      m = mix(model);
    return {
      format: "realityforge.response/1",
      law,
      dt: 0.02,
      load_g: model.grams,
      after: model.cutoff,
      reading_ticks: model.indices,
      coefficients: rows(36, (i) =>
        m.map(
          ([w, x, y, z, b], c) =>
            w * W[0][i][c] +
            x * W[1][i][c] +
            y * W[2][i][c] +
            z * W[3][i][c] +
            (i === 35 ? b : 0),
        ),
      ),
      note: "Empirical sensor response under the same mounting and load. No contact, pose or safety inference.",
    };
  }
  function alternatives(model, t, c, radius) {
    const p = point(model, t, c),
      direction = model.inverse(p.g);
    const norm = Math.sqrt(dot(direction, p.g));
    const step = direction.map((z) => (z * radius) / norm);
    const lo = model.theta.map((x, j) => x - step[j]);
    const hi = model.theta.map((x, j) => x + step[j]);
    return { lo, hi, width: norm * model.noise[c] * radius };
  }
  // Rank the prefix samples by the exact reduction in the squared
  // half-width for one future quantity, without reading their values.
  function advise(model, t, c) {
    const { g } = point(model, t, c);
    const inverse = model.inverse;
    const target = inverse(g);
    const before = dot(g, target),
      options = [];
    for (let j = 19; j < model.cutoff; j += 20) {
      if (model.indices.includes(j)) continue;
      const u = rows(6, (i) => point(model, j, i).g);
      const p = u.map(inverse);
      const mat = u.map((v, i) => p.map((w, k) => dot(v, w) + Number(i === k)));
      const d = u.map((x) => dot(x, target));
      const better = before - dot(d, solve(mat)(d));
      options.push({ tick: j, ratio: Math.sqrt(Math.max(0, better) / before) });
    }
    return options.sort((a, b) => a.ratio - b.ratio || a.tick - b.tick)[0];
  }
  function score(hat, obs, start) {
    let x = 0,
      y = 0;
    for (let i = start; i < hat.length; i++) {
      const d = hat[i].map((v, c) => v - obs[i][c]);
      x += Math.hypot(d[0], d[1], d[2]);
      y += Math.hypot(d[3], d[4], d[5]);
    }
    return [
      (x * 1000) / (hat.length - start),
      (y * 1000) / (hat.length - start),
    ];
  }
  function run(doc, { law, plan, gain = 1, extras = [] }) {
    if (law === "phase" && gain !== 1)
      throw new Error("Choose a history model to change the angle program.");
    const angle = command(doc.angle, doc.cutoff, gain);
    const group = profiles(doc, law, angle);
    const indices = [...doc.schedules[plan], ...extras].sort((a, b) => a - b);
    const model = fit(
      group,
      doc.grams,
      doc.noise,
      doc.cutoff,
      indices,
      indices.map((i) => doc.observed[i]),
    );
    const hat = predict(model);
    if (
      hat.some((v) => v.some((z) => !Number.isFinite(z) || Math.abs(z) > 100))
    )
      throw new Error("Unstable response.");
    return {
      angle,
      model,
      hat,
      error: gain === 1 ? score(hat, doc.observed, doc.cutoff) : null,
    };
  }
  root.RF_B = {
    run,
    fit,
    mix,
    score,
    point,
    advise,
    predict,
    compile,
    alternatives,
    profiles,
    features,
    command,
    evaluate,
    dot,
  };
})(globalThis);
