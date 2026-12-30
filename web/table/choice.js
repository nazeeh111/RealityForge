// Minimax placement with one scalar observation in any planar direction.
// All distances in this module use millimetres. The mechanical model uses
// metres. No trajectory beyond the supplied decision time enters the search.
(function (root) {
  "use strict";
  const K = root.RF_TABLE,
    { check, mean, dist, plus, diff } = K;
  const range = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
  const dot = (x, y) => x[0] * y[0] + x[1] * y[1];
  const signless = (a) => ((a % Math.PI) + Math.PI) % Math.PI;
  const unit = (theta) => [Math.cos(theta), Math.sin(theta)];
  // One guard per half-interval, identical in search and response. Compare
  // endpoint to endpoint to keep closed support even at a rounding boundary.
  const radius = (b) => b + 1e-8;
  const contains = (z, v, r) => z - r <= v && v <= z + r;
  const mm = (p) => [1000 * p[0], 1000 * p[1]];
  function worst(cost, keep) {
    check(keep.length, "No response matches the reading.");
    let best = Infinity,
      action = -1,
      witness = -1;
    for (let a = 0; a < cost[0].length; a++) {
      let gap = -1,
        index = -1;
      for (const m of keep)
        if (cost[m][a] > gap) {
          gap = cost[m][a];
          index = m;
        }
      if (gap < best) {
        best = gap;
        action = a;
        witness = index;
      }
    }
    return { mm: best, action, witness };
  }
  // The uncertainty interval of each projected center has half-width bound.
  // The possible sets of worlds change only where two intervals first touch.
  // At a touching orientation, closed support can only make the worst loss
  // larger. There is no need to tune a grid of direction angles.
  function cells(points, bound) {
    const theta = [0, Math.PI],
      r = radius(bound);
    for (let i = 1; i < points.length; i++)
      for (let j = 0; j < i; j++) {
        const delta = diff(points[i], points[j]),
          len = Math.hypot(...delta);
        if (len <= 2 * r) continue;
        const phi = Math.atan2(delta[1], delta[0]),
          a = Math.acos((2 * r) / len);
        theta.push(signless(phi - a), signless(phi + a));
      }
    theta.sort((a, b) => a - b);
    const angles = [];
    for (let i = 1; i < theta.length; i++) {
      const width = theta[i] - theta[i - 1];
      if (width > 1e-12)
        angles.push({ theta: (theta[i] + theta[i - 1]) * 0.5, width });
    }
    // Large angular cells first. No particular position axis is privileged.
    return angles.sort((a, b) => b.width - a.width || a.theta - b.theta);
  }
  function projection(points, theta) {
    const axis = unit(theta);
    const meanPoint = [
      mean(points.map((p) => p[0])),
      mean(points.map((p) => p[1])),
    ];
    const z = points.map((p) => dot(diff(p, meanPoint), axis));
    return { origin: meanPoint, axis, z };
  }
  function covered(cost, z, bound) {
    // It suffices to test left boundaries. A compatible set at a reading
    // remains compatible at its largest lower endpoint.
    const r = radius(bound);
    let loss = -1,
      witness;
    for (let i = 0; i < z.length; i++) {
      const value = z[i] - r;
      const eligible = [];
      for (let j = 0; j < z.length; j++)
        if (contains(z[j], value, r)) eligible.push(j);
      const best = worst(cost, eligible);
      if (best.mm > loss) {
        loss = best.mm;
        witness = { value, eligible, ...best };
      }
    }
    return { mm: loss, witness };
  }
  // Is there an action under the threshold for every possible reading?
  // A 31-bit mask represents all admissible actions for one hidden state.
  function permits(z, bound, allowed) {
    const r = radius(bound);
    for (let i = 0; i < z.length; i++) {
      let common = allowed[i];
      const value = z[i] - r;
      for (let k = 0; k < z.length; k++) {
        if (contains(z[k], value, r)) common &= allowed[k];
        if (!common) return false;
      }
    }
    return true;
  }
  function masks(cost, ceiling) {
    return cost.map((row) =>
      row.reduce((mask, w, a) => (w < ceiling ? mask | (1 << a) : mask), 0),
    );
  }
  function optimize(sites, cost, bound) {
    check(
      Number.isFinite(bound) &&
        bound >= 0 &&
        bound <= 1000 &&
        cost.length > 0 &&
        cost.length <= 64 &&
        cost[0].length > 0 &&
        cost[0].length <= 31 &&
        cost.every(
          (r) =>
            r.length === cost[0].length &&
            r.every((y) => Number.isFinite(y) && y >= 0),
        ),
      "Invalid placement errors or sensor bound.",
    );
    const n = cost.length,
      all = range(n, (i) => i);
    check(
      sites.length > 0 &&
        sites.length <= 16 &&
        sites.every(
          (q) =>
            q.points?.length === n &&
            q.points.every(
              (p) =>
                p.length === 2 &&
                p.every((v) => Number.isFinite(v) && Math.abs(v) < 1e6),
            ),
        ),
      "Invalid inspection positions.",
    );
    const before = worst(cost, all);
    const oracle = Math.max(...cost.map((v) => Math.min(...v)));
    let top = before.mm,
      selected = null,
      visited = 0,
      complete = 0;
    let allowed = masks(cost, top);
    const candidates = [];
    for (const { node, points } of sites) {
      const list = cells(points, bound);
      complete += list.length;
      const origin = [
        mean(points.map((p) => p[0])),
        mean(points.map((p) => p[1])),
      ];
      for (const cell of list)
        candidates.push({ node, points, origin, ...cell });
    }
    candidates.sort(
      (a, b) => b.width - a.width || a.node - b.node || a.theta - b.theta,
    );
    const z = new Float64Array(n);
    for (const c of candidates) {
      if (top <= oracle) break;
      const v = unit(c.theta);
      for (let j = 0; j < n; j++)
        z[j] =
          (c.points[j][0] - c.origin[0]) * v[0] +
          (c.points[j][1] - c.origin[1]) * v[1];
      visited++;
      if (!permits(z, bound, allowed)) continue;
      const now = covered(cost, z, bound);
      if (now.mm < top) {
        top = now.mm;
        selected = {
          node: c.node,
          origin: c.origin,
          axis: v,
          angle: c.theta,
          width: c.width,
          z: Array.from(z),
          witness: now.witness,
        };
        allowed = masks(cost, top);
      }
    }
    return {
      before,
      oracle,
      bound,
      after: top,
      saving: before.mm - top,
      selected,
      visited,
      complete,
    };
  }
  function respond(question, cost, value) {
    check(
      question.selected && Number.isFinite(value),
      "Enter a signed reading.",
    );
    const { selected, bound } = question;
    const near = selected.z.map((z) => Math.abs(z - value));
    const keep = selected.z.flatMap((v, i) =>
      contains(v, value, radius(bound)) ? [i] : [],
    );
    const nearest = Math.min(...near);
    if (!keep.length) return { keep, value, nearest, mismatch: true };
    const result = worst(cost, keep);
    check(
      result.mm <= question.after,
      "Reading exceeds the simulated bound. Recompute the plan.",
    );
    return { keep, value, nearest, mismatch: false, ...result };
  }
  function engine(raw) {
    const ratio = (a, b) => {
      const x = a / b,
        y = Math.floor(x);
      return (
        a - b * (x - y < 0.5 || (x - y === 0.5 && y % 2 === 0) ? y : y + 1)
      );
    };
    const api = new WebAssembly.Instance(new WebAssembly.Module(raw), {
      math: {
        atan2: Math.atan2,
        cos: Math.cos,
        sin: Math.sin,
        remainder: ratio,
      },
    }).exports;
    return function simulate(p, proposals, entry) {
      const n = p.ends.length,
        m = proposals.length;
      let tail = Number(api.__heap_base.value);
      function allocate(k) {
        const offset = tail;
        tail += 8 * k;
        return offset;
      }
      const start = allocate(64),
        drivers = allocate(6 * n),
        cfg = allocate(8),
        moves = allocate(48 * m),
        out = allocate(288 * m),
        diagnosis = allocate(2 * m);
      const pages = Math.ceil((tail - api.memory.buffer.byteLength) / 65536);
      if (pages > 0) api.memory.grow(pages);
      const view = (ptr, n) => new Float64Array(api.memory.buffer, ptr, n);
      view(start, 64).set(p.start.flat(3));
      view(drivers, n * 6).set(
        p.ends.flatMap((e, i) => [...e.flat(2), ...p.turns[i][0]]),
      );
      const L = entry.law;
      view(cfg, 8).set(
        [
          "stretch",
          "hub",
          "plug",
          "drag",
          "rounding",
          "memory",
          "hold",
          "step",
        ].map((k) => L[k]),
      );
      view(moves, 48 * m).set(proposals.flatMap((v) => v.flat(1)));
      const result = api.rf_options(
        n,
        m,
        L.iterations,
        K.types.indexOf(L.law),
        entry.side,
        start,
        drivers,
        cfg,
        moves,
        out,
        diagnosis,
      );
      check(
        !result,
        "Continuation rejected. Check the grip paths, rod and settings (" +
          result +
          ").",
      );
      const curves = view(out, 288 * m),
        strain = view(diagnosis, 2 * m);
      const at = (a, t) =>
        range(16, (j) => {
          const k = ((a * 9 + t) * 16 + j) * 2;
          return [curves[k], curves[k + 1]];
        });
      return {
        current: at(0, 0),
        traces: range(m, (a) => range(9, (t) => at(a, t))),
        strain: Array.from(strain),
      };
    };
  }
  function isolate(program, tick, lead) {
    K.validate(program);
    check(
      Number.isInteger(lead) &&
        program.start[0][lead] &&
        Number.isInteger(tick) &&
        tick >= 1 &&
        tick < program.ends.length &&
        tick < 2992,
      "Move to a recorded step between tick 1 and 2991.",
    );
    const one = (x) => x.map((row) => [row[lead]]);
    return {
      format: "rf-planar/1",
      dt: 0.25,
      start: one(program.start),
      ends: one(program.ends.slice(0, tick + 1)),
      turns: one(program.turns.slice(0, tick + 1)),
      law: program.law,
    };
  }
  function menu(reach) {
    check(
      Number.isFinite(reach) && reach >= 1 && reach <= 240,
      "Use a movement limit from 1 to 240 mm.",
    );
    return [
      [0, 0],
      ...range(2, (k) =>
        range(12, (j) => {
          const p = unit((j * Math.PI) / 6),
            z = (reach * (k + 1)) / 2;
          return [p[0] * z, p[1] * z];
        }),
      ).flat(1),
    ];
  }
  function futures(p, moves, handle) {
    check([0, 1].includes(handle), "Choose an end to move.");
    return moves.map((delta) =>
      range(8, (t) => {
        const u = (t + 1) / 8,
          s = u * u * (3 - 2 * u);
        const z = p.ends
          .at(-1)[0]
          .map((x, i) => (i === handle ? plus(x, delta, s / 1000) : x));
        return [...z.flat(), ...p.turns.at(-1)[0]];
      }),
    );
  }
  function continued(p, plan, entry) {
    const ends = [
      ...p.ends,
      ...plan.map((r) => [[r.slice(0, 2), r.slice(2, 4)]]),
    ];
    const turns = [...p.turns, ...plan.map((r) => [r.slice(4)])];
    return K.branch({ ...p, ends, turns, law: entry.law }, [entry.side]);
  }
  function prepare(program, tick, lead, reach, handle) {
    const prefix = isolate(program, tick, lead);
    check(prefix.law.iterations > 0, "Set a positive solve budget.");
    const moves = menu(reach),
      plans = futures(prefix, moves, handle);
    const laws = [prefix.law];
    const seen = new Set();
    const keyOf = (law) =>
      Object.keys(law)
        .sort()
        .map((k) => law[k])
        .join("/");
    seen.add(keyOf(prefix.law));
    for (const law of root.RF_VIDEO.menu()) {
      if (!seen.has(keyOf(law))) laws.push(law);
      seen.add(keyOf(law));
    }
    // Both directions are retained, even if they coincide up to the current
    // tick. A future compression can expose the ambiguity for the first time.
    const entries = laws.flatMap((law) =>
      [1, -1].map((side) => ({ law, side })),
    );
    return {
      prefix,
      moves,
      plans,
      entries,
      responses: [],
      lead,
      handle,
      reach,
      tick,
    };
  }
  function options(program, tick, lead, reach, handle, run) {
    const set = prepare(program, tick, lead, reach, handle);
    set.responses = set.entries.map((m) => run(set.prefix, set.plans, m));
    return set;
  }
  async function interactive(program, tick, lead, reach, handle, run, pause) {
    const set = prepare(program, tick, lead, reach, handle);
    let start = performance.now();
    for (const entry of set.entries) {
      set.responses.push(run(set.prefix, set.plans, entry));
      if (performance.now() - start >= 45) {
        if (!(await pause(set.responses.length, set.entries.length)))
          return null;
        start = performance.now();
      }
    }
    return set;
  }
  function design(set, j, goal, bound, objective = "miss") {
    check(
      j > 0 &&
        j < 15 &&
        Number.isInteger(j) &&
        goal.length === 2 &&
        goal.every((x) => Number.isFinite(x) && Math.abs(x) <= 90000),
      "Choose an interior target.",
    );
    check(
      ["miss", "regret"].includes(objective),
      "Choose worst miss or regret.",
    );
    const miss = set.responses.map((r) =>
      r.traces.map((path) => dist(mm(path.at(-1)[j]), goal)),
    );
    const regret = miss.map((row) => {
      const floor = Math.min(...row);
      return row.map((mm) => mm - floor);
    });
    const cost = objective === "regret" ? regret : miss;
    const sites = range(14, (k) => ({
      node: k + 1,
      points: set.responses.map((r) => mm(r.current[k + 1])),
    }));
    const question = optimize(sites, cost, bound);
    return {
      set,
      j,
      goal: goal.slice(),
      cost,
      miss,
      regret,
      objective,
      question,
      sites,
    };
  }
  function apply(report, value = null) {
    const { cost, question, set } = report;
    const d =
      value === null
        ? {
            ...question.before,
            value: null,
            keep: range(cost.length, (i) => i),
            mismatch: false,
          }
        : respond(question, cost, value);
    if (d.mismatch) return d;
    const { witness, action } = d;
    const strain = Math.max(
      ...d.keep.flatMap((i) =>
        set.responses[i].strain.slice(2 * action, 2 * action + 2),
      ),
    );
    const path = set.responses[witness].traces[action];
    const gap = Math.max(...d.keep.map((i) => report.miss[i][action]));
    const avoidable = Math.max(...d.keep.map((i) => report.regret[i][action]));
    const noChange = Math.max(...d.keep.map((i) => report.miss[i][0]));
    return {
      ...d,
      strain,
      path,
      gap,
      avoidable,
      noChange,
      delta: set.moves[action],
      program: continued(set.prefix, set.plans[action], set.entries[witness]),
    };
  }
  function record(
    report,
    value = null,
    source = value === null ? "none" : "entered",
  ) {
    const { set, question, j, goal } = report;
    const response = apply(report, value);
    const { prefix, entries, moves, tick, lead, handle, reach } = set;
    const decision = {
      format: "rf-table-decision/1",
      units: "mm",
      tick,
      lead,
      handle,
      reach,
      goal,
      node: j,
      bound: question.bound,
      objective: report.objective,
      prefix,
      entries,
      moves,
      question: {
        before: question.before,
        after: question.after,
        bound: question.bound,
        oracle: question.oracle,
        saving: question.saving,
        selected:
          question.selected &&
          (({ width, ...fields }) => fields)(question.selected),
      },
      value,
      source,
      status: response.mismatch ? "mismatch" : "simulation",
      compatible: response.keep,
    };
    if (!response.mismatch)
      Object.assign(decision, {
        action: response.action,
        scenario: response.witness,
        program: response.program,
        worst_mm: response.mm,
        miss_mm: response.gap,
        regret_mm: response.avoidable,
        strain: response.strain,
      });
    return decision;
  }
  root.RF_CHOICE = {
    engine,
    menu,
    continued,
    futures,
    projection,
    isolate,
    options,
    interactive,
    design,
    optimize,
    worst,
    covered,
    respond,
    apply,
    record,
  };
})(globalThis);
