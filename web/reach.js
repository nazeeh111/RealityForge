// A static target constrains the objective, never a time-varying boundary.
// Reproduce the two-waypoint search in the depth importer with edited models.
(function (F) {
  "use strict";
  const { check, sub, add, mul, norm, average, clip } = F;
  const length = (p) =>
    p.slice(1).reduce((a, x, i) => a + norm(sub(x, p[i])), 0);
  const interior = (p) => p.slice(2, -2);

  function validateTarget(d) {
    const t = d.trial,
      n = t.start[1].length,
      z = d.shape_goal;
    check(
      d.source?.kind === "depth" &&
        !d.observation &&
        !d.monitor &&
        !d.world.correction &&
        !d.world.drift &&
        t.chains.length === 1 &&
        t.chains[0].every((v, i) => i === v) &&
        n >= 6 &&
        n <= 48 &&
        t.driver.length >= 12 &&
        t.driver.every((row) =>
          row.every((pt, i) => pt[0] === Number(i < 2 || i >= n - 2)),
        ) &&
        Array.isArray(z) &&
        z.length === n &&
        z.every(
          (p) =>
            Array.isArray(p) &&
            p.length === 3 &&
            p.every((a) => Number.isFinite(a) && Math.abs(a) < 100),
        ),
      "A shape goal needs an ordered rope with two imposed endpoint pairs and no recording.",
    );
    const p = t.start[1];
    check(
      p.every((v) => v.every((x) => Math.abs(x) < 100)) &&
        p.slice(1).every((x, i) => norm(sub(x, p[i])) > 1e-6),
      "Degenerate shape segment.",
    );
  }
  function shapeTrace(d, xyz) {
    const goal = interior(d.shape_goal);
    return xyz.map((p) =>
      average(interior(p).map((v, i) => norm(sub(v, goal[i])) * 1000)),
    );
  }
  function shapeScore(d, xyz) {
    return average(shapeTrace(d, xyz.slice(-10)));
  }
  // A lower bound for the specified action class. Each marked point must
  // lie in every anchor ball enlarged by the allowed intervening arclength.
  function shapeLimits(d, radius, extra = 0.05) {
    validateTarget(d);
    check(
      Number.isFinite(radius) &&
        radius >= 0 &&
        radius <= 1 &&
        Number.isFinite(extra) &&
        extra >= 0,
      "Invalid travel or extension bound.",
    );
    const x = d.trial.start[1],
      n = x.length,
      y = d.shape_goal,
      s = [0];
    for (let i = 1; i < n; i++) s.push(s.at(-1) + norm(sub(x[i], x[i - 1])));
    const anchors = [0, 1, n - 2, n - 1],
      dist = (i) => (i < 2 ? 0 : radius);
    const lower = y.map((p, i) =>
      Math.max(
        0,
        ...anchors.map(
          (j) =>
            norm(sub(p, x[j])) - dist(j) - (1 + extra) * Math.abs(s[i] - s[j]),
        ),
      ),
    );
    return {
      initial: s.at(-1),
      difference: length(y) - s.at(-1),
      tipMiss:
        Math.max(
          ...anchors.map((j) => Math.max(0, norm(sub(y[j], x[j])) - dist(j))),
        ) * 1000,
      freeMiss: average(interior(lower)) * 1000,
      lower,
      extra,
      radius,
    };
  }
  // Test all interior vertices together. D is the unscaled first difference.
  // For any edge vector sequence p with ||(Dp)_i|| <= 1, summation by
  // parts bounds the best possible sum of Euclidean errors from below.
  // Optimize a witness by Chambolle-Pock. Its validity does not require
  // convergence. G uses the original inner anchors instead of their goals.
  function shapeCertificate(d, radius) {
    validateTarget(d);
    check(
      Number.isFinite(radius) && radius >= 0 && radius <= 1,
      "Invalid grip displacement.",
    );
    const x = d.trial.start[1].slice(1, -1),
      m = x.length - 2;
    const g = [x[0], ...interior(d.shape_goal), x.at(-1)];
    const lengths = x.slice(1).map((v, i) => norm(sub(v, x[i])));
    const limits = lengths.map((v, j) => v * 1.05 + (j === m ? radius : 0));
    const delta = g.slice(1).map((v, i) => sub(v, g[i]));
    const tau = 0.46 / average(lengths),
      sigma = 0.46 * average(lengths);
    const shrink = (v, t) =>
      mul(v, Math.max(0, 1 - t / Math.max(norm(v), 1e-40)));
    const zero = [0, 0, 0];
    let p = limits.map(() => zero),
      over = p,
      w = p.slice(1),
      score = 0,
      best = p;
    // Group shrinkage handles both the edge norms and the dual of the
    // adjacent-difference constraint. tau*sigma*||D||^2 < 1.
    for (let k = 0; k < 600; k++) {
      w = w.map((v, i) =>
        shrink(add(v, mul(sub(over[i + 1], over[i]), sigma)), sigma),
      );
      const next = p.map((v, j) => {
        const adjoint = sub(w[j - 1] || zero, w[j] || zero);
        return shrink(
          add(v, mul(sub(delta[j], adjoint), tau)),
          tau * limits[j],
        );
      });
      over = next.map((v, j) => sub(mul(v, 2), p[j]));
      p = next;
      if (k % 5 !== 4) continue;
      const maxJump = Math.max(
        1,
        ...p.slice(1).map((v, i) => norm(sub(v, p[i]))),
      );
      const value =
        p.reduce((a, v, j) => a + F.dot(v, delta[j]) - norm(v) * limits[j], 0) /
        maxJump;
      if (value > score) {
        score = value;
        best = p.map((v) => mul(v, 1 / maxJump));
      }
    }
    // Quantize with room for rounding the adjacent differences. The
    // optimizer's floating-point score never supplies the displayed claim.
    const denominator = 10000000;
    const vectors = best.map((v) =>
      v.map((z) => Math.round(z * (denominator - 4))),
    );
    const um = boundMicrometres(x, g, vectors, denominator, radius);
    // A primal witness brackets the optimum of the *relaxation*. The
    // interior displacements are dual to adjacent differences. Project
    // the last grip into its ball, then mix with the strictly feasible
    // start by just enough to remove residual constraint violations.
    const guess = interior(d.shape_goal).map((v, i) => add(v, w[i]));
    const v = sub(guess.at(-1), x.at(-1));
    const offset = mul(
      v,
      Math.min(1, Math.max(0, radius - 1e-10) / Math.max(1e-20, norm(v))),
    );
    const attempt = [x[0], ...guess, add(x.at(-1), offset)];
    let alpha = 1;
    for (let j = 0; j <= m; j++) {
      const dif = norm(sub(attempt[j + 1], attempt[j])) - lengths[j];
      if (dif > 0) alpha = Math.min(alpha, (0.05 * lengths[j] - 1e-10) / dif);
    }
    const pose = guess.map((v, i) =>
      add(x[i + 1], mul(sub(v, x[i + 1]), alpha)),
    );
    const limit = Math.ceil(
      average(pose.map((v, i) => norm(sub(v, g[i + 1])))) * 1e6 + 1e-5,
    );
    check(limit >= um, "Inconsistent geometry bracket.");
    return {
      format: "realityforge.reach/1",
      extension_percent: 5,
      radius_m: radius,
      interior_points: m,
      denominator,
      vectors,
      minimum_error_um: um,
      witness_m: pose,
      upper_shift_m: mul(offset, alpha),
      witness_error_um: limit,
    };
  }

  // A conservative integer check in nanometres. All coordinates are
  // smaller than 100 m, so converting each binary64 coordinate and
  // rounding to integer nm changes it by < 1 nm. A coordinate difference
  // has < 2 nm error and a span length has < 4 nm error.
  function boundMicrometres(x, g, vectors, denominator, radius) {
    const vector = (a) => a.map(BigInt);
    const nm = (v) => vector(v.map((z) => Math.round(z * 1e9)));
    const sq = (v) => v.reduce((s, j) => s + j * j, 0n);
    const ceilRoot = (n) => {
      if (n === 0n) return 0n;
      let a = 1n << BigInt(Math.ceil(n.toString(2).length / 2));
      for (;;) {
        const b = (a + n / a) / 2n;
        if (b >= a) return a * a === n ? a : a + 1n;
        a = b;
      }
    };
    const scale = BigInt(denominator),
      p = vectors.map(vector);
    let total = 0n;
    for (let j = 0; j < p.length; j++) {
      if (j)
        check(
          sq(sub(p[j], p[j - 1])) <= scale * scale,
          "Infeasible bound witness.",
        );
      const span = ceilRoot(sq(sub(nm(x[j + 1]), nm(x[j])))) + 4n;
      let cap = (105n * span + 99n) / 100n;
      if (j === p.length - 1) cap += BigInt(Math.ceil(1e9 * radius)) + 1n;
      const target = sub(nm(g[j + 1]), nm(g[j]));
      total += p[j].reduce(
        (s, v, k) => s + v * (target[k] + (v < 0n ? 2n : -2n)),
        0n,
      );
      total -= cap * ceilRoot(sq(p[j]));
    }
    return Number(
      (total > 0n ? total : 0n) / (1000n * scale * BigInt(p.length - 1)),
    );
  }

  function shapePath(t, move) {
    const n = t.start[1].length;
    const { middle, end } = move;
    check(
      [middle, end].every(
        (p) =>
          Array.isArray(p) &&
          p.length === 3 &&
          p.every(Number.isFinite) &&
          norm(p) <= 1.000001,
      ),
      "Unusable waypoints.",
    );
    const ramp = (u) => 0.5 - 0.5 * Math.cos(Math.PI * clip(u, 0, 1));
    const driver = t.driver.map((p, k) => {
      if (k < 2) return p;
      const u = (k - 1) / (t.driver.length - 2),
        a = ramp(u / 0.44),
        b = ramp((u - 0.44) / 0.38);
      const v = add(mul(middle, a - b), mul(end, b));
      return p.map((cmd, i) =>
        !cmd[0]
          ? cmd
          : [1, ...(i < n - 2 ? t.start[1][i] : add(t.start[1][i], v))],
      );
    });
    return { ...t, driver };
  }
  function shapeStats(d, runs) {
    const x = d.trial.start[1],
      rest = x.slice(1).map((p, i) => norm(sub(p, x[i])));
    return runs.map(({ xyz }) => {
      let peak = 1,
        clear = Infinity;
      for (const p of xyz) {
        for (let j = 0; j < p.length; j++) {
          if (j) peak = Math.max(peak, norm(sub(p[j], p[j - 1])) / rest[j - 1]);
          clear = Math.min(clear, p[j][2]);
        }
      }
      return {
        error: shapeScore(d, xyz),
        peak: peak - 1,
        clear: clear * 1000 - (d.source.inferred_radius_mm || 0),
      };
    });
  }
  async function searchShape(d, c, radius, progress = async () => {}) {
    const x = d.trial.start[1],
      last = x.length - 1;
    const limits = shapeLimits(d, radius);
    check(!c.pins.length, "Remove added pins before comparing shape moves.");
    check(
      !c.self,
      "Turn off segment self-contact for this bounded search. Recheck the chosen move with it enabled.",
    );
    const base = F.experiment(
      d,
      { ...c, ...F.actionDefaults(), member: "mean" },
      false,
    );
    F.validate(base);
    const chord = sub(x[last - 1], x[1]);
    const reach = Math.max(norm(chord), length(x.slice(1, -1)));
    function limit(v) {
      let q = add(chord, v);
      q = sub(mul(q, Math.min(1, reach / Math.max(1e-9, norm(q)))), chord);
      return mul(q, Math.min(1, radius / Math.max(1e-9, norm(q))));
    }
    const cache = new Map();
    function evaluate(middle, end) {
      middle = limit(middle);
      end = limit(end);
      const key = [...middle, ...end].map((v) => v.toFixed(8)).join(",");
      if (cache.has(key)) return cache.get(key);
      const t = shapePath(d.trial, { middle, end });
      const costs = base.world.members.map((m) =>
        shapeScore(d, F.simulate(m.model, t).xyz),
      );
      check(costs.every(Number.isFinite), "Nonfinite path cost");
      const sol = { middle, end, costs, worst: Math.max(...costs) };
      cache.set(key, sol);
      return sol;
    }
    const origin = [0, 0, 0],
      v = limit(sub(d.shape_goal[last], x[last]));
    const hold = evaluate(origin, origin),
      direct = evaluate(mul(v, 0.5), v);
    let best = hold.worst <= direct.worst ? hold : direct;
    for (const scale of [0.55, 0.275, 0.1375, 0.06875]) {
      for (const pos of ["end", "middle"]) {
        const s = best;
        for (const sign of [1, -1]) {
          for (let axis = 0; axis < 3; axis++) {
            await progress(cache.size);
            const q = { middle: s.middle.slice(), end: s.end.slice() };
            q[pos][axis] += radius * scale * sign;
            const z = evaluate(q.middle, q.end);
            if (z.worst < best.worst) best = z;
          }
        }
      }
    }
    return { hold, direct, best, size: cache.size, limits };
  }
  Object.assign(F, {
    validateTarget,
    shapeTrace,
    shapeCertificate,
    shapeScore,
    shapeStats,
    shapeLimits,
    shapePath,
    searchShape,
  });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
