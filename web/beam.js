// Loaded pose mechanics. Positions and driver in metres, output trace in SI.
// No reference array is passed across the WebAssembly boundary.
(function (F) {
  "use strict";
  const { check, norm, add, sub, mul, dot, cross, unit, indices } = F;
  const format = "realityforge.equilibrium/1";
  const modes = ["translate", "local", "left", "distributed", "right"];
  const row = (a, n) =>
    Array.isArray(a) && a.length === n && a.every(Number.isFinite);
  const deg = Math.PI / 180;
  const span = (p, n) => indices(n - 1, (i) => norm(sub(p[i + 1], p[i])));
  let kernel;
  async function initBeam(bytes) {
    kernel = (await WebAssembly.instantiate(bytes, { math: Math })).instance
      .exports;
  }
  function beamLayout(t) {
    const parent = t.chains[0],
      trunk = parent.length,
      n = t.start[1].length;
    const fixed = t.driver[0].flatMap((p, i) => (p[0] ? [i] : []));
    const [a, b, c] = fixed;
    check(
      trunk >= 5 &&
        trunk <= 32 &&
        n <= 64 &&
        parent.every((x, i) => x === i) &&
        fixed.length === 3 &&
        a <= trunk - 4 &&
        b === trunk - 2 &&
        c === trunk - 1 &&
        t.frame[0] === a &&
        t.frame[1] === c &&
        t.driver.every((p) => p.every((u, i) => u[0] === t.driver[0][i][0])),
      "Use a numbered trunk with one near pin and the last two points driven throughout.",
    );
    const roots = Array(n).fill(-1);
    for (const [i, ...arm] of t.chains.slice(1)) {
      check(i > a && i < b, "Attach branches strictly between the grips.");
      for (const j of arm) roots[j] = i;
    }
    return { n, trunk, fixed, a, b, c, roots };
  }
  function canLoad(t) {
    try {
      beamLayout(t);
      return true;
    } catch {
      return false;
    }
  }
  function validateBeam(d) {
    check(
      d.format === format && d.units === "m" && d.up === "z",
      "Expected a loaded program in metres, Z up.",
    );
    const t = d.trial;
    F.validateTrial(t);
    const { n, trunk } = beamLayout(t),
      p = d.config;
    check(
      row(d.lengths, trunk - 1) && d.lengths.every((x) => x >= 0.001 && x <= 3),
      "Use 1 mm to 3 m trunk spans.",
    );
    check(
      p &&
        modes.includes(p.transport) &&
        Number.isInteger(p.iterations) &&
        p.iterations >= 0 &&
        p.iterations <= 120 &&
        [p.stretch, p.socket].every(
          (x) => Number.isFinite(x) && x >= 0 && x <= 1e5,
        ) &&
        [p.roll_left, p.roll_right].every(
          (x) => Number.isFinite(x) && Math.abs(x) <= Math.PI + 1e-10,
        ),
      "Invalid penalties, iteration count or orientation.",
    );
    check(
      Number.isFinite(d.half_angle_deg) &&
        d.half_angle_deg > 0 &&
        d.half_angle_deg <= 80 &&
        Number.isFinite(d.reading_bound_mm) &&
        d.reading_bound_mm >= 0 &&
        d.reading_bound_mm <= 100,
      "Check assumed roll range and sensor error.",
    );
    if (d.observation != null)
      check(
        Array.isArray(d.observation) &&
          d.observation.length === t.driver.length &&
          d.observation.every(
            (frame, k) =>
              Array.isArray(frame) &&
              frame.length === n &&
              frame.every(
                (v, i) =>
                  row(v, 3) &&
                  (!t.driver[k][i][0] ||
                    norm(sub(v, t.driver[k][i].slice(1))) < 1e-8) &&
                  (k >= 2 ||
                    !t.observed[k][i] ||
                    norm(sub(v, t.start[k][i])) < 1e-8),
              ),
          ),
        "Reference does not match the measured start or driver.",
      );
    if (d.completion) {
      const h = d.completion,
        j = h.index;
      check(
        Number.isInteger(j) &&
          j > 0 &&
          j < n &&
          j !== trunk - 1 &&
          !t.driver[1][j][0] &&
          t.observed.every((p) => p.every((seen, i) => seen === (i !== j))) &&
          row(h.axis, 3) &&
          Math.abs(norm(h.axis) - 1) < 1e-8 &&
          Number.isFinite(h.expected_mm2) &&
          h.expected_mm2 >= 0 &&
          h.mean?.length === 2 &&
          h.mean.every(
            (v, k) => row(v, 3) && norm(sub(t.start[k][j], v)) < 1e-10,
          ) &&
          h.covariance?.length === 6 &&
          h.covariance.every((v) => row(v, 6)) &&
          h.points?.length === 12 &&
          h.points.every((q) => q.length === 2 && q.every((v) => row(v, 3))),
        "Invalid conditional pose information.",
      );
      const y = h.points.map((v) => v.flat()),
        mu = h.mean.flat();
      for (let i = 0; i < 6; i++) {
        check(
          Math.abs(F.average(y.map((z) => z[i])) - mu[i]) < 1e-9,
          "Wrong hypothesis mean.",
        );
        for (let k = 0; k < 6; k++) {
          const c = F.average(y.map((z) => (z[i] - mu[i]) * (z[k] - mu[k])));
          check(
            Math.abs(c - h.covariance[i][k]) < 1e-10,
            "Wrong hypothesis covariance.",
          );
        }
      }
    }
    return d;
  }
  function beamFromTrial(d) {
    const t = d.trial;
    return validateBeam({
      format,
      units: "m",
      up: "z",
      label: d.label,
      trial: t,
      source: {
        kind: d.source?.kind || "import",
        label: d.source?.label || "Pose and grip paths",
        synthetic: !!d.source?.synthetic,
      },
      observation: d.observation,
      lengths: span(t.start[1], t.chains[0].length),
      config: {
        stretch: 50,
        socket: 5,
        iterations: 12,
        transport: "distributed",
        roll_left: 0,
        roll_right: 0,
      },
      half_angle_deg: 20,
      reading_bound_mm: 3,
    });
  }
  function beamDefaults(d, action) {
    const p = d.config;
    return {
      ...action,
      member: p.transport,
      stretch: p.stretch,
      socket: p.socket,
      rollLeft: p.roll_left / deg,
      rollRight: p.roll_right / deg,
      angleRange: d.half_angle_deg,
      readingError: d.reading_bound_mm,
      iterations: p.iterations,
      span: d.trial.frame[0],
      length: 1,
      section: 1,
      choice: -1,
      measurement: null,
      pins: [],
      goal: 95,
    };
  }
  function beamChanged(d, c) {
    const base = beamDefaults(d, {});
    const action = !!(c.x || c.y || c.z || c.program !== "record");
    const model = [
      "stretch",
      "socket",
      "rollLeft",
      "rollRight",
      "iterations",
      "section",
      "length",
      "member",
      "measurement",
      "choice",
    ].some((k) => c[k] !== base[k]);
    return {
      action,
      model,
      env: false,
      simulation: action,
      edited: action || model,
    };
  }
  function beamProgram(d, c, t) {
    check(
      c.pins?.length === 0 && !c.release,
      "Use the dynamics model for new pins and releases.",
    );
    const { a, b, trunk } = beamLayout(t);
    const change = beamChanged(d, c);
    let lengths = d.lengths;
    let source = {
      kind: change.action ? "intervention" : d.source?.kind || "import",
      label: String(d.source?.label || "Loaded start"),
      synthetic: !!d.source?.synthetic,
      edited: !!(change.edited || d.source?.edited),
    };
    let reading = d.reading;
    if (c.choice !== -1 || c.measurement !== null) {
      const h = d.completion;
      check(
        h && Number.isInteger(c.choice) && c.choice >= -1 && c.choice < 12,
        "No matching completion hypothesis.",
      );
      let pair = h.points[c.choice] ?? h.mean;
      const j = h.index;
      if (c.measurement !== null) {
        check(
          !reading &&
            Number.isFinite(c.measurement) &&
            Math.abs(c.measurement) <= 100000 &&
            c.choice === -1,
          "Use a single scalar with the mean hypothesis.",
        );
        const v = h.axis,
          g = h.covariance.map((r) => dot(r.slice(3), v));
        const noise = 0.002,
          den = dot(v, g.slice(3)) + noise ** 2;
        const gap = c.measurement / 1000 - dot(v, h.mean[1]);
        check(den > 0, "Singular update.");
        const q = add(h.mean.flat(), mul(g, gap / den));
        pair = [q.slice(0, 3), q.slice(3)];
        reading = {
          kind: c.archived
            ? d.source?.synthetic
              ? "simulation"
              : "archived"
            : "user",
          axis: v,
          mm: c.measurement,
          standardized: gap / Math.sqrt(den),
        };
      }
      t = {
        ...t,
        start: t.start.map((p, k) => p.map((v, i) => (i === j ? pair[k] : v))),
      };
      lengths = span(t.start[1], trunk);
      source = {
        ...source,
        hypothesis: c.measurement === null ? c.choice + 1 : "scalar update",
      };
    }
    check(
      Number.isInteger(c.span) && c.span >= a && c.span < b,
      "Choose a free trunk span between the grips.",
    );
    lengths = lengths.map(
      (v, i) =>
        v * (i >= a && i < b ? c.length : 1) * (i === c.span ? c.section : 1),
    );
    const out = {
      format,
      units: "m",
      up: "z",
      trial: t,
      label: String(d.label),
      source,
      lengths,
      config: {
        stretch: c.stretch,
        socket: c.socket,
        iterations: c.iterations,
        transport: c.member,
        roll_left: c.rollLeft * deg,
        roll_right: c.rollRight * deg,
      },
      half_angle_deg: c.angleRange,
      reading_bound_mm: c.readingError,
    };
    if (reading)
      out.reading = {
        kind: reading.kind || "user",
        axis: reading.axis,
        mm: reading.mm,
        standardized: reading.standardized,
      };
    if (d.completion && c.choice === -1 && c.measurement === null)
      out.completion = d.completion;
    return validateBeam(out);
  }
  function beamSolve(t, p, metric) {
    check(kernel, "The equilibrium solver is not initialized.");
    const { n, trunk, a, fixed, roots } = beamLayout(t),
      frames = t.driver.length;
    let next = Math.ceil(Number(kernel.__heap_base.value) / 8);
    const pack = [];
    const put = (x) => {
      const addr = next;
      if (typeof x === "number") next += x;
      else {
        pack.push([addr, x]);
        next += x.length;
      }
      return addr * 8;
    };
    const options = put([p.stretch, p.socket, p.roll_left, p.roll_right]),
      initial = put(t.start.flat(2)),
      drive = put(t.driver.flatMap((s) => fixed.flatMap((i) => s[i].slice(1)))),
      parents = put(roots),
      lengths = put(metric),
      reference = put(t.start[1].slice(0, trunk).flat()),
      dest = put(frames * n * 3),
      detail = put(frames * 6);
    const extra = next * 8 - kernel.memory.buffer.byteLength;
    if (extra > 0) kernel.memory.grow(Math.ceil(extra / 65536));
    const data = new Float64Array(kernel.memory.buffer);
    for (const [where, arr] of pack) data.set(arr, where);
    const status = kernel.rf_beam(
      frames,
      n,
      trunk,
      a,
      p.iterations,
      modes.indexOf(p.transport),
      options,
      initial,
      drive,
      parents,
      lengths,
      reference,
      dest,
      detail,
    );
    check(
      !status,
      "Degenerate configuration (" +
        status +
        "). Shorten the move or check the initial pose.",
    );
    const xyz = indices(frames, (k) =>
      indices(n, (j) => {
        const v = dest / 8 + 3 * (k * n + j);
        return [data[v], data[v + 1], data[v + 2]];
      }),
    );
    const trace = indices(frames, (k) =>
      Array.from(data.subarray(detail / 8 + 6 * k, detail / 8 + 6 * k + 6)),
    );
    check(
      trace.every((z) => row(z, 6) && z[5] <= 1e-10 * (1 + z[0])),
      "Local iteration increased the objective.",
    );
    return { xyz, trace };
  }
  // Reuse the solved trunk. A common roll perturbation rotates every arm
  // around its own centered tangent and leaves all driver positions fixed.
  function rolled(t, x, angle) {
    const { roots } = beamLayout(t),
      c = Math.cos(angle),
      s = Math.sin(angle);
    return x.map((p, k) =>
      k < 2
        ? p
        : p.map((v, j) => {
            const i = roots[j];
            if (i < 0) return v;
            const w = unit(sub(p[i + 1], p[i - 1])),
              r = sub(v, p[i]);
            return add(
              p[i],
              add(
                mul(r, c),
                add(mul(cross(w, r), s), mul(w, (1 - c) * dot(w, r))),
              ),
            );
          }),
    );
  }
  function rollArcs(t, pose, degrees) {
    return t.chains.slice(1).map((branch) => {
      const i = branch[0],
        v = pose[branch.at(-1)];
      const unitAxis = unit(sub(pose[i + 1], pose[i - 1])),
        offset = sub(v, pose[i]);
      const right = cross(unitAxis, offset),
        r = cross(right, unitAxis);
      return indices(25, (j) => {
        const angle = (j / 12 - 1) * degrees * deg;
        return add(
          v,
          add(mul(r, Math.cos(angle) - 1), mul(right, Math.sin(angle))),
        );
      });
    });
  }
  function beamReplay(d) {
    validateBeam(d);
    const central = beamSolve(d.trial, d.config, d.lengths);
    const alternatives = [central];
    if (d.config.transport !== "translate" && d.trial.chains.length > 1)
      for (const sign of [-1, 1])
        alternatives.push({
          xyz: rolled(d.trial, central.xyz, sign * d.half_angle_deg * deg),
        });
    return {
      runs: alternatives,
      mean: central.xyz,
      trace: central.trace,
      hybrid: null,
    };
  }
  Object.assign(F, {
    initBeam,
    beamLayout,
    canLoad,
    validateBeam,
    beamFromTrial,
    beamDefaults,
    beamChanged,
    beamProgram,
    beamReplay,
    rolled,
    rollArcs,
  });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
