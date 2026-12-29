// Local numerical bindings. This layer never accepts observation suffixes.
(function (F) {
  "use strict";
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const mul = (a, s) => a.map((v) => v * s);
  const norm = (a) => Math.hypot(...a);
  const unit = (a) => mul(a, 1 / (norm(a) || 1));
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const clip = (x, a, b) => Math.max(a, Math.min(b, x));
  const edges = (chains) =>
    chains.flatMap((path) => path.slice(1).map((i, k) => [path[k], i]));
  const indices = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
  const average = (x) => x.reduce((a, b) => a + b, 0) / x.length;
  const pair = (p, a, b) => mul(add(p[a], p[b]), 0.5);
  function basis(d, yaw = true) {
    const len = Math.hypot(d[0], d[1]);
    return !yaw || len < 1e-10 ? [1, 0] : [d[0] / len, d[1] / len];
  }
  const local = ([x, y, z], [c, s]) => [c * x + s * y, -s * x + c * y, z];
  const world = ([x, y, z], [c, s]) => [c * x - s * y, s * x + c * y, z];
  const isRow = (p, n) =>
    Array.isArray(p) && p.length === n && p.every(Number.isFinite);
  const check = (v, message) => {
    if (!v) throw Error(message);
  };
  const isBeam = (doc) => doc?.format === "realityforge.equilibrium/1";
  let cpu, decision, bounds;
  async function init(mechanics, blood, probe) {
    bounds = probe
      ? (await WebAssembly.instantiate(probe)).instance.exports
      : null;
    cpu = (await WebAssembly.instantiate(mechanics)).instance.exports;
    decision = (await WebAssembly.instantiate(blood)).instance.exports;
    if (decision.__wasm_call_ctors) decision.__wasm_call_ctors();
  }

  function safeguard(
    w,
    loss,
    x,
    noise = 6,
    bias = 12,
    error = 4,
    contamination = 0.1,
  ) {
    check(bounds, "Load the protected planner runtime.");
    check(
      w.length > 0 &&
        w.length <= 32 &&
        loss.length > 0 &&
        loss.length <= 64 &&
        x.length > 0 &&
        x.length <= 50000 &&
        [w, ...loss, ...x].every((v) => isRow(v, w.length)),
      "Mismatched planning inputs",
    );
    const values = [w, loss.flat(), x.flat(), Array(6).fill(0)];
    let end = (Number(bounds.__heap_base.value) + 7) & ~7;
    const offsets = values.map((v) => {
      const base = end;
      end += v.length * 8;
      return base;
    });
    if (end > bounds.memory.buffer.byteLength)
      bounds.memory.grow(
        Math.ceil((end - bounds.memory.buffer.byteLength) / 65536),
      );
    values.forEach((v, i) =>
      new Float64Array(bounds.memory.buffer, offsets[i], v.length).set(v),
    );
    const status = bounds.rf_protect(
      w.length,
      loss.length,
      x.length,
      noise,
      bias,
      error,
      contamination,
      ...offsets,
    );
    check(status === 0, "Invalid ambiguity bounds");
    const [gain, index, threshold, no, yes, base] = new Float64Array(
      bounds.memory.buffer,
      offsets[3],
      6,
    );
    return { gain, index, threshold, no, yes, base };
  }

  function validateTrial(t) {
    check(
      Array.isArray(t.start) && t.start.length === 2,
      "Two initial frames required",
    );
    const n = t.start[0].length,
      time = t.driver.length;
    check(
      n >= 3 && n <= 96 && time >= 3 && time <= 3000 && time * n <= 150000,
      "Use 3–96 points and at most 3,000 frames or 150,000 point positions",
    );
    check(
      t.dt >= 0.0001 && t.dt <= 0.1 && Number.isFinite(t.dt),
      "Expected positive uniform steps in seconds",
    );
    const used = new Set();
    t.chains.forEach((path, j) => {
      check(
        Array.isArray(path) &&
          path.length >= (j ? 2 : 3) &&
          (!j || used.has(path[0])),
        "Invalid trunk or branch root",
      );
      path.slice(j ? 1 : 0).forEach((i) => {
        check(
          Number.isInteger(i) && i >= 0 && i < n && !used.has(i),
          "Invalid landmark or cycle",
        );
        used.add(i);
      });
    });
    check(used.size === n, "Incomplete landmark coverage");
    check(
      t.frame.length === 2 &&
        t.frame[0] !== t.frame[1] &&
        t.frame.every((i) => used.has(i)),
      "Invalid orientation anchors",
    );
    check(
      t.start.every((p) => p.length === n && p.every((a) => isRow(a, 3))),
      "Incomplete starting pose",
    );
    check(
      t.observed?.length === 2 &&
        t.observed.every(
          (row) => row.length === n && row.every((x) => typeof x === "boolean"),
        ),
      "Missing observation mask",
    );
    for (let f = 0; f < time; f++) {
      check(t.driver[f].length === n, "Driver count changed");
      t.driver[f].forEach((p, i) => {
        check(
          isRow(p, 4) && (p[0] === 1 || p.every((v) => v === 0)),
          "Free outcomes must be zeroed",
        );
        if (f < 2 && p[0])
          check(
            t.observed[f][i] && norm(sub(p.slice(1), t.start[f][i])) < 1e-8,
            "Starting grip observations disagree",
          );
      });
    }
  }
  function validate(d) {
    if (isBeam(d)) return F.validateBeam(d);
    check(
      d.format === "realityforge.world/1" && d.units === "m" && d.up === "z",
      "Use a metric RealityForge world or capture",
    );
    validateTrial(d.trial);
    const t = d.trial,
      n = t.start[0].length;
    const w = d.world;
    check(
      w.members.length > 0 &&
        w.members.length <= 12 &&
        isRow(w.weights, w.members.length) &&
        w.weights.every((v) => v >= 0) &&
        Math.abs(w.weights.reduce((a, b) => a + b, 0) - 1) < 1e-7,
      "Invalid model weights",
    );
    for (const m of w.members) {
      const a = m.model,
        h = a.mass.length - n;
      check(
        h >= 0 &&
          a.mass.length <= 96 &&
          isRow(a.mass, n + h) &&
          isRow(a.settings, 12) &&
          Number.isInteger(a.settings[0]) &&
          a.settings[0] >= 1 &&
          a.settings[0] <= 8 &&
          Number.isInteger(a.settings[1]) &&
          a.settings[1] >= 1 &&
          a.settings[1] <= 40,
        "Invalid model settings",
      );
      check(
        a.links.length <= 480 &&
          a.bends.length <= 320 &&
          a.links.every((row) => isRow(row, 5)) &&
          a.bends.every((row) => isRow(row, 8)),
        "Bad constraint layout",
      );
      check(
        t.driver.length *
          a.settings[0] *
          a.settings[1] *
          (a.links.length +
            a.bends.length +
            (a.settings[11] ? a.links.length ** 2 : 0)) <
          1e8,
        "Reduce rollout size or solver work",
      );
      if (h)
        check(
          a.latent.length === 2 &&
            a.latent.every(
              (p) => p.length === h && p.every((x) => isRow(x, 3)),
            ),
          "Missing generated starts",
        );
    }
    if (w.correction) {
      const r = w.correction;
      check(
        ["driver", "state", "raw", "contrast"].includes(r.kind) &&
          typeof r.yaw === "boolean" &&
          Array.isArray(r.controls) &&
          r.controls.length >= 2 &&
          r.controls.length < n &&
          new Set(r.controls).size === r.controls.length &&
          r.controls.every((i) => Number.isInteger(i) && i >= 0 && i < n),
        "Invalid correction inputs",
      );
      check(
        isRow(w.rest, edges(t.chains).length) &&
          w.rest.every((v) => v > 0) &&
          Array.isArray(r.coef) &&
          r.coef.length <= 12000 &&
          r.coef.every((v) => isRow(v, n * 3)) &&
          isRow(r.center, r.coef.length) &&
          isRow(r.scale, r.coef.length) &&
          r.scale.every((v) => v > 0) &&
          isRow(r.offset, n * 3),
        "Malformed correction coefficients",
      );
    }
    if (d.observation) {
      check(
        d.observation.length === t.driver.length &&
          d.observation.every(
            (p) => p.length === n && p.every((x) => isRow(x, 3)),
          ),
        "Malformed observations",
      );
      check(
        t.driver.every((row, f) =>
          row.every(
            (p, i) =>
              p[0] === 0 || norm(sub(d.observation[f][i], p.slice(1))) < 1e-7,
          ),
        ),
        "Recording and imposed paths do not match",
      );
    }
    if (d.shape_goal) {
      check(
        F.validateTarget,
        "Load the shape-planning module for depth goals.",
      );
      F.validateTarget(d);
    }
    if (d.monitor) validateMonitor(d);
    if (d.scan) {
      check(F.checkScan, "Load the scan module to replay sensor data.");
      F.checkScan(d);
    }
    return d;
  }
  function validateMonitor(d) {
    const t = d.trial,
      m = d.monitor,
      n = t.start[0].length;
    check(
      d.observation &&
        !d.world.drift &&
        !d.world.correction &&
        Math.abs(t.dt - 1 / 30) <= 1e-6 &&
        t.driver.length >= 16 &&
        t.driver.length <= 600,
      "The two-fork comparison needs a 30 Hz recording and two poses.",
    );
    const degree = Array(n).fill(0);
    for (const [a, b] of edges(t.chains)) {
      degree[a]++;
      degree[b]++;
    }
    const grips = t.driver[0].flatMap((q, i) => (q[0] ? [i] : []));
    check(
      grips.length === 2 &&
        t.driver.every((row) =>
          row.every((q, i) => q[0] === Number(grips.includes(i))),
        ) &&
        grips.includes(t.chains[0][0]) &&
        grips.includes(t.chains[0].at(-1)),
      "Two constant anchors required for this study.",
    );
    const targets = degree.flatMap((k, i) => (k === 2 ? [i] : []));
    check(
      targets.length > 0 &&
        m.score_ids.length === targets.length &&
        targets.every((v, i) => m.score_ids[i] === v) &&
        m.delay_frames === 1,
      "Invalid measurement mask.",
    );
    const locations = degree.flatMap((k, i) =>
      k !== 2 && !grips.includes(i) ? [i] : [],
    );
    check(
      [4, 5].includes(locations.length) &&
        locations.length === m.locations.length &&
        locations.every((i) =>
          m.locations.some(
            (x) =>
              x.point === i &&
              Number.isFinite(x.validation_mm) &&
              x.validation_mm >= 0 &&
              x.kind === (degree[i] === 1 ? "tip" : "junction"),
          ),
        ) &&
        Number.isInteger(m.slot) &&
        m.locations[m.slot]?.point === m.point,
      "Invalid instrument candidates.",
    );
    const ngrid = locations.length === 4 ? 21 : 25,
      width = 60 + 9 * ngrid,
      mfit = m.fit;
    const matrix = (x, h, w) =>
      Array.isArray(x) && x.length === h && x.every((r) => isRow(r, w));
    check(
      mfit &&
        mfit.slot === m.slot &&
        matrix(mfit.weights, ngrid, 12) &&
        matrix(mfit.gain, 9, 3 * ngrid) &&
        isRow(mfit.head.mu, width) &&
        isRow(mfit.head.std, width) &&
        mfit.head.std.every((x) => x > 0) &&
        matrix(mfit.head.coef, width, 3 * ngrid) &&
        isRow(mfit.head.offset, 3 * ngrid),
      "Unsupported observer coefficients.",
    );
    for (const label of ["open", "assisted"]) {
      const motion = m[label];
      check(
        motion.length === t.driver.length &&
          motion.every(
            (row, f) =>
              row.length === n &&
              row.every(
                (p, i) =>
                  isRow(p, 3) &&
                  (f >= 2 || norm(sub(p, t.start[f][i])) < 1e-8) &&
                  (!t.driver[f][i][0] ||
                    norm(sub(p, t.driver[f][i].slice(1))) < 1e-8),
              ),
          ),
        "Stored estimate does not match the starting poses or anchors.",
      );
      const loss = errors(t, motion, d.observation, targets).mean;
      check(
        Math.abs(loss - m[label + "_mm"]) < 1e-5,
        "Comparison error disagrees with the recording.",
      );
    }
  }

  function sensorCSV(doc) {
    validate(doc);
    return (
      [
        "time_s,x_m,y_m,z_m",
        ...doc.observation
          .slice(0, -1)
          .map((pose, i) =>
            [i * doc.trial.dt, ...pose[doc.monitor.point]].join(","),
          ),
      ].join("\n") + "\n"
    );
  }

  function monitorProgram(doc) {
    validate(doc);
    const {
      trial: t,
      monitor: { fit },
    } = doc;
    const {
      slot,
      weights,
      gain,
      head: { mu, std, coef, offset },
    } = fit;
    const { chains, dt, start, driver, frame, observed } = t;
    return {
      format: "realityforge.observer-replay/1",
      units: "m",
      up: "z",
      trial: { chains, dt, start, driver, frame, observed },
      fit: { slot, weights, gain, head: { mu, std, coef, offset } },
    };
  }

  function simulate(m, t) {
    const visible = t.start[0].length,
      n = m.mass.length,
      T = t.driver.length;
    const offsets = [],
      counts = [
        15,
        6 * n,
        T * n * 4,
        n,
        m.links.length * 5,
        m.bends.length * 8,
        T * n * 3,
        T * n,
      ];
    let end = (Number(cpu.__heap_base.value) + 7) & ~7;
    for (const count of counts) {
      offsets.push(end);
      end += 8 * count;
    }
    if (end > cpu.memory.buffer.byteLength)
      cpu.memory.grow(Math.ceil((end - cpu.memory.buffer.byteLength) / 65536));
    const arrays = counts.map(
      (length, i) => new Float64Array(cpu.memory.buffer, offsets[i], length),
    );
    const [cfg, initial, cmd, mass, links, bends, p, flags] = arrays;
    cfg.set([t.dt, ...m.settings, t.chains[0][0], t.chains[0].at(-1)]);
    for (let f = 0; f < 2; f++) {
      for (let i = 0; i < n; i++)
        initial.set(
          i < visible ? t.start[f][i] : m.latent[f][i - visible],
          3 * (f * n + i),
        );
    }
    cmd.fill(0);
    for (let f = 0; f < T; f++)
      for (let j = 0; j < visible; j++)
        cmd.set(t.driver[f][j], 4 * (n * f + j));
    mass.set(m.mass);
    m.links.forEach((a, i) => links.set(a, i * 5));
    m.bends.forEach((a, i) => bends.set(a, i * 8));
    const status = cpu.rf_solve(
      n,
      T,
      m.links.length,
      m.bends.length,
      ...offsets,
    );
    if (status)
      throw Error(
        "Solver rejected " +
          [
            "",
            "size",
            "scene",
            "starting pose",
            "link",
            "bend",
            "driver",
            "unstable motion",
          ][status],
      );
    const data = indices(T, (f) =>
      indices(n, (i) => {
        const k = 3 * (f * n + i);
        return [p[k], p[k + 1], p[k + 2]];
      }),
    );
    return {
      xyz: data.map((row) => row.slice(0, visible)),
      full: data,
      flags: Array.from(flags),
      n,
    };
  }

  function blood(w, loss, p = null) {
    const list = [w, loss.flat(), p || [0, 0]];
    const pointers = [];
    try {
      for (const row of list) {
        const ptr = decision.blood_alloc(row.length * 8, 16) >>> 0;
        check(ptr, "Cannot allocate decision buffer");
        pointers.push(ptr, row.length);
        new Float64Array(decision.memory.buffer, ptr, row.length).set(row);
      }
      const result = p
        ? decision.rf_probe_value(...pointers)
        : decision.rf_decide(...pointers);
      check(
        result >= 0 && Number.isFinite(result),
        "Decision kernel rejected an input",
      );
      if (p) return result;
      const [risk, regret] = new Float64Array(
        decision.memory.buffer,
        pointers[4],
        2,
      );
      return { index: result, risk, regret };
    } finally {
      for (let i = 0; i < pointers.length; i += 2)
        decision.blood_free(pointers[i], pointers[i + 1] * 8);
    }
  }
  function project(x, t, lengths) {
    const es = edges(t.chains),
      n = x[0].length,
      deg = new Float64Array(n);
    for (const [a, b] of es) {
      deg[a]++;
      deg[b]++;
    }
    for (let f = 2; f < x.length; f++) {
      const q = x[f],
        mobile = t.driver[f].map((d) => 1 - d[0]);
      const v = indices(n, () => [0, 0, 0]);
      for (let j = 0; j < 5; j++) {
        v.forEach((row) => row.fill(0));
        es.forEach(([a, b], k) => {
          const r = sub(q[b], q[a]),
            mult =
              (1 - lengths[k] / Math.max(1e-8, norm(r))) /
              Math.max(1, mobile[a] + mobile[b]);
          for (let j = 0; j < 3; j++) {
            v[a][j] += mult * r[j];
            v[b][j] -= mult * r[j];
          }
        });
        for (let i = 0; i < n; i++)
          q[i] = add(q[i], mul(v[i], (0.9 * mobile[i]) / deg[i]));
      }
    }
    return x;
  }
  function combine(w, seq) {
    return seq[0].map((p, f) =>
      p.map((_, i) =>
        indices(3, (k) => w.reduce((s, v, j) => s + v * seq[j][f][i][k], 0)),
      ),
    );
  }
  function correct(x, group, t, r, rest) {
    const u = t.driver,
      n = x[0].length,
      c = r.controls;
    const h = x.map((p) => c.map((i) => p[i]));
    const q = h.map((p) =>
      c.length === 4
        ? [sub(p[2], p[1]), sub(p[1], p[0]), sub(p[3], p[2])]
        : p.slice(1).map((a, j) => sub(a, p[j])),
    );
    const newPins = u[0].flatMap((a, i) => (a[0] && !c.includes(i) ? [i] : []));
    const dist = indices(n, (i) => (newPins.includes(i) ? 0 : 3));
    for (let j = 0; j < 3; j++)
      for (const [a, b] of edges(t.chains)) {
        dist[a] = Math.min(dist[a], dist[b] + 1);
        dist[b] = Math.min(dist[b], dist[a] + 1);
      }
    const y = x.map((p, f) => {
      if (f < 2) return structuredClone(t.start[f]);
      const [a, b] = t.frame,
        left = u[f][a].slice(1),
        right = u[f][b].slice(1);
      const root = mul(add(left, right), 0.5),
        frame = basis(sub(right, left), r.yaw);
      const v = [],
        push = (d) => v.push(...local(d, frame));
      q[f].forEach(push);
      for (const delay of [2, 5, 10, 16, 24, 33, 45, 58, 75, 95, 120]) {
        const k = Math.max(0, f - delay);
        for (const i of c.length === 4 ? [1, 2] : c.map((_, i) => i))
          push(sub(h[f][i], h[k][i]));
      }
      for (const d of [10, 28, 60])
        q[f].forEach((x, i) => push(sub(x, q[Math.max(0, f - d)][i])));
      if (!r.yaw) v.push(...root);
      if (r.kind !== "driver") {
        p.forEach((z) => push(sub(z, root)));
        p.forEach((z, i) => push(sub(z, x[Math.max(0, f - 6)][i])));
        if (r.kind === "contrast" || r.kind === "raw")
          for (const model of group)
            model[f].forEach((z, i) =>
              push(sub(z, r.kind === "contrast" ? p[i] : root)),
            );
      }
      const diff = [...r.offset];
      check(
        v.length === r.coef.length && diff.length === 3 * n,
        "Regression dimensions changed",
      );
      for (let l = 0; l < v.length; l++) {
        const value = clip((v[l] - r.center[l]) / r.scale[l], -5, 5);
        const row = r.coef[l];
        for (let k = 0; k < diff.length; k++) diff[k] += value * row[k];
      }
      return p.map((pt, i) => {
        if (u[f][i][0]) return u[f][i].slice(1);
        const raw = mul(
          world(diff.slice(3 * i, 3 * i + 3), frame),
          dist[i] / 3,
        );
        return add(
          pt,
          mul(
            raw,
            Math.min(1, 0.14 / Math.max(1e-9, norm(raw))) *
              (1 - Math.exp(-(f - 1) / 9)),
          ),
        );
      });
    });
    const result = project(y, t, rest);
    check(
      result.every((p) => p.every((row) => isRow(row, 3))),
      "Correction outside numeric range",
    );
    return result;
  }

  // A tangent-constrained member predicts the adjacent point by
  // translating its initial offset. It remains free in the scoring mask.
  function guided(t, m) {
    if (!m.tangent) return t;
    const n = t.start[0].length;
    check(
      t.chains.length === 1 && n >= 5 && t.chains[0].every((x, i) => x === i),
      "Use a single ordered chain for endpoint hypotheses",
    );
    const driver = t.driver.map((row, f) => {
      const q = [...row];
      for (const [i, j] of [
        [0, 1],
        [n - 1, n - 2],
      ]) {
        if (row[i][0] && !row[j][0])
          q[j] = [
            1,
            ...(f < 2
              ? t.start[f][j]
              : add(row[i].slice(1), sub(t.start[1][j], t.start[1][i]))),
          ];
      }
      return q;
    });
    return { ...t, driver };
  }
  function subtractDrift(t, w, x) {
    check(
      w.drift === "cross_memory_both_gated" && !w.correction,
      "Unknown drift correction.",
    );
    const p = t.start[1],
      n = p.length,
      T = t.driver.length;
    check(
      t.driver.every((row) =>
        row.every((q, i) => q[0] === Number(i === 0 || i === n - 1)),
      ),
      "The stationary correction requires both endpoints only.",
    );
    const lengths = p.slice(1).map((a, i) => norm(sub(a, p[i])));
    const length = lengths.reduce((x, y) => x + y, 0);
    const v = p
      .map((a, i) => norm(sub(a, t.start[0][i])) / t.dt)
      .sort((a, b) => a - b);
    const speed = (v[Math.floor(n / 2)] + v[Math.floor((n - 1) / 2)]) * 0.5;
    const fixed = {
      ...t,
      start: [p, p],
      observed: [t.observed[1], t.observed[1]],
      driver: Array(T).fill(t.driver[1]),
    };
    const reference = combine(
      w.weights,
      w.members.map((m) => simulate(m.model, guided(fixed, m)).xyz),
    );
    const first = basis(sub(p[n - 1], p[0]));
    const y = x.map((row, f) => {
      if (f < 2) return structuredClone(t.start[f]);
      const end = t.driver[f][n - 1].slice(1),
        left = t.driver[f][0].slice(1);
      const movement = 0.5 * (norm(sub(left, p[0])) + norm(sub(end, p[n - 1])));
      const r = basis(sub(end, left));
      const gate = Math.exp(
        -((speed / 0.18) ** 2) - (movement / (0.38 * length)) ** 2,
      );
      return row.map((z, i) =>
        i === 0 || i === n - 1
          ? z
          : add(
              z,
              mul(world(local(sub(p[i], reference[f][i]), first), r), gate),
            ),
      );
    });
    return project(y, t, lengths);
  }
  function replay(doc) {
    if (isBeam(doc)) return F.beamReplay(doc);
    const t = doc.trial,
      w = doc.world;
    const runs = w.members.map((m) => simulate(m.model, guided(t, m)));
    const group = runs.map((r) => r.xyz);
    const mean = combine(w.weights, group);
    // Preserve measured coordinates bit for bit, even when alternatives
    // share a pose and their weighted sum would round differently.
    for (let f = 0; f < mean.length; f++) {
      if (f < 2) {
        mean[f] = structuredClone(t.start[f]);
        continue;
      }
      for (let i = 0; i < mean[f].length; i++) {
        if (t.driver[f][i][0]) mean[f][i] = t.driver[f][i].slice(1);
      }
    }
    return {
      runs,
      mean,
      hybrid: w.drift
        ? subtractDrift(t, w, mean)
        : w.correction
          ? correct(mean, group, t, w.correction, w.rest)
          : null,
    };
  }
  function fromCapture(d) {
    check(
      d.format === "realityforge.capture/1" && d.up === "z" && d.units === "m",
      "Expected a z-up capture in metres",
    );
    const { xyz, chains, grips, dt } = d;
    check(xyz?.length >= 3 && xyz.length <= 3000, "Supply 3–3000 frames");
    const n = xyz[0].length;
    check(
      n >= 3 &&
        n <= 96 &&
        grips.length >= 2 &&
        grips.length < n &&
        grips.every((i) => Number.isInteger(i) && i >= 0 && i < n) &&
        new Set(grips).size === grips.length,
      "Check grip indices",
    );
    const driver = xyz.map((p) =>
      p.map((a, i) => (grips.includes(i) ? [1, ...a] : [0, 0, 0, 0])),
    );
    const t = {
      start: xyz.slice(0, 2),
      driver,
      dt,
      chains,
      frame: [grips[0], grips.at(-1)],
      observed: indices(2, () => Array(n).fill(true)),
    };
    validateTrial(t);
    const pose = t.start[1],
      es = edges(chains);
    const length = (i, j) => average(t.start.map((p) => norm(sub(p[i], p[j]))));
    const mass = Array(n).fill(0);
    es.forEach(([a, b]) => {
      mass[a] += length(a, b);
      mass[b] += length(a, b);
    });
    const mean = average(mass),
      frame = basis(sub(pose[chains[0].at(-1)], pose[chains[0][0]]));
    // The endpoint model is defined for a single ordered path, two
    // measured endpoints and a 30 Hz clock. The nearby tangent remains
    // a forecast. No interior observation after the second sample enters.
    const endpoint =
      chains.length === 1 &&
      n >= 5 &&
      grips.length === 2 &&
      grips[0] === 0 &&
      grips[1] === n - 1 &&
      chains[0].every((v, i) => v === i) &&
      Math.abs(dt - 1 / 30) < 1e-6;
    check(
      es.every(([a, b]) => length(a, b) >= 0.001 && length(a, b) <= 3),
      "Check scale and marker order. Expected 1 mm to 3 m per span.",
    );
    const candidates = endpoint
      ? [
          [800, 2.4, 1],
          [14000, 2.4, 1],
          [800, 2.4, 1],
          [14000, 2.4, 1],
        ]
      : [
          [2000, 2, 0],
          [14000, 3, 0.55],
          [480, 1.5, 0],
          [5000, 5, 0.8],
        ];
    const members = candidates.map(([bend, drag, memory], j) => {
      const links = es.map(([a, b]) => [
        a,
        b,
        endpoint ? norm(sub(pose[b], pose[a])) : length(a, b),
        3e6,
        Number(!endpoint && j === 2),
      ]);
      const bends = [];
      for (const path of chains)
        for (let k = 1; k < path.length - 1; k++) {
          const [a, b, c] = path.slice(k - 1, k + 2);
          if (!endpoint && j === 2 && grips.includes(b)) continue;
          const l = length(a, b),
            r = length(b, c),
            u = l / (l + r);
          const rest = local(
            sub(pose[b], add(mul(pose[a], 1 - u), mul(pose[c], u))),
            frame,
          );
          bends.push([
            a,
            b,
            c,
            u,
            bend * Math.min(8, (0.17 / (l + r)) ** 3),
            ...mul(rest, memory),
          ]);
        }
      return {
        ...(endpoint ? { tangent: j >= 2 } : {}),
        law: {
          bend,
          drag,
          memory,
          material: !endpoint && j === 2 ? "cord" : memory ? "set" : "straight",
          geometry: "pose",
          contact: endpoint
            ? j >= 2
              ? "translated tangent"
              : "point"
            : j === 2
              ? "pivot"
              : "elastic",
          joint: "hinge",
        },
        model: {
          links,
          bends,
          mass: mass.map((x) => clip(x / mean, 0.3, 2.5)),
          settings: [
            endpoint ? 8 : 1,
            endpoint ? 24 : 10,
            drag,
            9.81,
            -1000,
            0.4,
            0.004,
            0,
            0,
            0,
            0,
            0,
          ],
          latent: null,
        },
      };
    });
    return validate({
      format: "realityforge.world/1",
      label: d.label,
      units: "m",
      up: "z",
      trial: t,
      world: {
        family: endpoint ? "endpoints" : "prefix",
        ...(endpoint ? { drift: "cross_memory_both_gated" } : {}),
        members,
        weights: [0.25, 0.25, 0.25, 0.25],
      },
      observation: xyz,
      source: {
        ...d.source,
        kind: d.source?.kind || "import",
        calibration_count: 0,
      },
    });
  }

  function metricCSV(text) {
    const lines = text
      .replace(/^\uFEFF/, "")
      .trimEnd()
      .split(/\r?\n/);
    check(
      lines.length >= 4 && lines.length <= 3001,
      "Supply a CSV header and 3–3,000 complete rows.",
    );
    const fields = lines
        .shift()
        .split(",")
        .map((q) => q.trim()),
      n = (fields.length - 1) / 3;
    check(
      fields[0] === "time_s" &&
        Number.isInteger(n) &&
        n >= 3 &&
        n <= 96 &&
        n * lines.length <= 150000,
      "Expected time_s and three columns per point, with 3–96 points.",
    );
    for (let i = 0; i < n; i++)
      for (let j = 0; j < 3; j++)
        check(
          fields[3 * i + j + 1] === i + "." + "xyz"[j],
          "Use the order time_s,0.x,0.y,0.z,1.x,1.y,1.z,…",
        );
    const times = [];
    const xyz = lines.map((line, k) => {
      const a = line.split(",").map((v) => v.trim());
      check(
        a.length === fields.length &&
          a.every(
            (v) =>
              /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(v) &&
              Number.isFinite(Number(v)),
          ),
        "Missing or invalid number on row " + (k + 2) + ".",
      );
      const vals = a.map(Number);
      times.push(vals[0]);
      return indices(n, (i) => vals.slice(i * 3 + 1, i * 3 + 4));
    });
    const steps = times
      .slice(1)
      .map((v, i) => v - times[i])
      .sort((a, b) => a - b);
    const dt =
      (steps[Math.floor(steps.length / 2)] +
        steps[Math.floor((steps.length - 1) / 2)]) *
      0.5;
    check(
      dt >= 0.0001 &&
        dt <= 0.1 &&
        steps.every((x) => Math.abs(x - dt) <= Math.max(1e-6, 0.005 * dt)),
      "Use a uniform clock in seconds. Check for missing or repeated frames.",
    );
    return { dt, xyz, n };
  }
  function toCapture(input, name, chains, grips, scale) {
    check(scale === 1 || scale === 0.001, "Choose metres or millimetres.");
    const ids = (str) =>
      str.split(",").map((token) => {
        check(
          /^\d+$/.test(token.trim()),
          "List zero-based IDs separated by commas.",
        );
        return Number(token);
      });
    const paths = chains
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter((s) => s.length)
      .map(ids);
    const xyz = input.xyz.map((p) => p.map((v) => mul(v, scale)));
    check(
      xyz.every((p) => p.every((v) => v.every((k) => Math.abs(k) <= 100))),
      "Check the units. Positions exceed 100 m.",
    );
    return {
      format: "realityforge.capture/1",
      units: "m",
      up: "z",
      dt: input.dt,
      xyz,
      chains: paths,
      grips: ids(grips),
      label: name.trim() || "Imported trial",
      source: {
        kind: "import",
        label: "Local metric CSV",
        measurement: "Imported XYZ positions",
        assumptions: "Uniform sampling, Z up, fixed landmark identity",
      },
    };
  }
  function errors(t, x, truth, ids = null) {
    const subset = ids ? new Set(ids) : null;
    const trace = x.map((row, k) => {
      const free = row.flatMap((p, i) =>
        t.driver[k][i][0] || (subset && !subset.has(i))
          ? []
          : [norm(sub(p, truth[k][i])) * 1000],
      );
      return free.length ? average(free) : 0;
    });
    return { trace, mean: average(trace.slice(2)) };
  }
  Object.assign(F, {
    add,
    sub,
    mul,
    norm,
    unit,
    cross,
    dot,
    clip,
    edges,
    indices,
    average,
    pair,
    check,
    init,
    safeguard,
    validate,
    validateTrial,
    isBeam,
    simulate,
    blood,
    replay,
    guided,
    combine,
    errors,
    monitorProgram,
    project,
    basis,
    local,
    world,
    sensorCSV,
    fromCapture,
    metricCSV,
    toCapture,
  });
})(typeof module !== "undefined" ? module.exports : (window.Forge = {}));
