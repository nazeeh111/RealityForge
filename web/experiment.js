// Counterfactual actions and a finite decision experiment. No outcome arguments.
(function (F) {
  "use strict";
  const {
    sub,
    add,
    mul,
    clip,
    norm,
    edges,
    indices,
    average,
    check,
    simulate,
    blood,
  } = F;
  function grips(t) {
    const es = edges(t.chains),
      names = [];
    t.driver[1].forEach((v, i) => {
      if (v[0] === 0) return;
      const last = names.at(-1);
      if (
        last &&
        last.at(-1) === i - 1 &&
        es.some(([a, b]) => a === i - 1 && b === i)
      )
        last.push(i);
      else names.push([i]);
    });
    return names;
  }
  const defaults = (d) => {
    if (F.isBeam(d)) return F.beamDefaults(d, actionDefaults());
    const p = d.trial.start[1],
      trunk = d.trial.chains[0],
      h = Math.min(...p.map((v) => v[2])),
      m = p[trunk[Math.floor(trunk.length / 2)]];
    const s = d.world.members[0].model.settings;
    return {
      member:
        d.scan && (d.observation || d.stream || d.arrivals)
          ? "scan"
          : d.monitor
            ? "saved_open"
            : d.world.correction || d.world.drift
              ? "hybrid"
              : "mean",
      weights: [...d.world.weights],
      bend: 1,
      drag: 1,
      length: 1,
      span: 0,
      section: 1,
      gravity: s[3],
      forceSupport: false,
      ground: s[4] > -999,
      floor: s[4] > -999 ? s[4] : h - 0.05,
      obstacle: s[7] > 0,
      radius: s[7] || 0.065,
      ballX: s[7] ? s[8] : m[0],
      ballY: s[7] ? s[9] : m[1],
      ballZ: s[7] ? s[10] : h - 0.02,
      self: Boolean(s[11]),
      friction: s[5],
      pins: [],
      goal: 95,
      evidence: 0,
      receipts: [],
      ...actionDefaults(),
    };
  };
  const actionDefaults = () => ({
    program: "record",
    shapeMove: null,
    profile: "ramp",
    grip: 0,
    x: 0,
    y: 0,
    z: 0,
    start: 0.05,
    duration: 0.62,
    release: false,
  });
  function changed(d, c) {
    if (F.isBeam(d)) return F.beamChanged(d, c);
    const base = defaults(d);
    const action = !!(
      c.x ||
      c.y ||
      c.z ||
      c.release ||
      c.pins.length ||
      c.program !== "record"
    );
    const override = d.world.family !== "support" || c.forceSupport;
    const env =
      !!c.forceSupport ||
      ["gravity", "self", "friction"].some((k) => c[k] !== base[k]) ||
      (override &&
        (c.ground !== base.ground ||
          c.obstacle !== base.obstacle ||
          (c.ground && c.floor !== base.floor) ||
          (c.obstacle &&
            ["radius", "ballX", "ballY", "ballZ"].some(
              (k) => c[k] !== base[k],
            ))));
    const model =
      ["length", "section", "bend", "drag"].some((k) => c[k] !== 1) ||
      !!c.evidence;
    return {
      action,
      model,
      env,
      simulation: action || env,
      edited: action || env || model,
    };
  }
  function makeTrial(t, c) {
    if (c.program === "shape") {
      check(c.shapeMove && F.shapePath, "No waypoints for this trial.");
      t = F.shapePath(t, c.shapeMove);
    }
    const gr = grips(t)[c.grip] || [],
      n = t.driver.length;
    const driver = t.driver.map((p, f) => {
      if (f < 2) return p;
      const r = clip(((f - 1) / (n - 2) - c.start) / c.duration, 0, 1);
      const factor =
        c.profile === "wave"
          ? Math.sin(r * 4 * Math.PI) * Math.sin(Math.PI * r) ** 2
          : 0.5 - 0.5 * Math.cos(Math.PI * r * (c.profile === "pulse" ? 2 : 1));
      const delta = mul([c.x, c.y, c.z], factor / 1000);
      return p.map((cmd, i) => {
        if (c.pins.includes(i)) return [1, ...t.start[1][i]];
        if (!cmd[0]) return cmd;
        const point =
          c.program === "record" || c.program === "shape"
            ? cmd.slice(1)
            : t.start[1][i];
        if (!gr.includes(i)) return [1, ...point];
        return c.release && r >= 1 ? [0, 0, 0, 0] : [1, ...add(point, delta)];
      });
    });
    return { ...t, driver };
  }
  function tune(m, c, t, keepSupport) {
    const s = [...m.settings],
      visible = t.start[0].length;
    s[2] = clip(s[2] * c.drag, 0, 1000);
    s[3] = c.gravity;
    if (!keepSupport) s[4] = c.ground ? c.floor : -1000;
    s[5] = c.friction;
    if (!keepSupport) {
      s[7] = c.obstacle ? c.radius : 0;
      s[8] = c.ballX;
      s[9] = c.ballY;
      s[10] = c.ballZ;
    }
    s[11] = Number(c.self);
    const [a, b] = edges(t.chains)[c.span];
    const hidden = m.links
      .filter((e) => e[4] !== 2 && e[0] === a && e[1] >= visible)
      .map((e) => e[1])
      .find((v) => m.links.some((e) => e[0] === v && e[1] === b));
    const links = m.links.map(([i, j, l, k, h]) => {
      const local =
        (i === a && j === b) ||
        (i === a && j === hidden) ||
        (i === hidden && j === b);
      return [i, j, l * c.length * (local ? c.section : 1), k, h];
    });
    const bends = m.bends.map((row) => {
      const copy = [...row];
      copy[4] *= c.bend;
      return copy;
    });
    return { ...m, links, bends, settings: s };
  }
  function archive(d, c) {
    if (!d?.monitor || changed(d, c).edited) return null;
    return c.member === "saved_open"
      ? d.monitor.open
      : c.member === "saved_sensor"
        ? d.monitor.assisted
        : null;
  }
  function experiment(d, c, select = true) {
    if (select && c.member === "scan")
      throw Error("Export the sensor program and its log separately.");
    if (select && archive(d, c))
      throw Error(
        "Export the observer fit, or choose an editable mechanical model.",
      );
    if (c.program === "shape")
      check(d.shape_goal, "The stored waypoints require a target.");
    const change = changed(d, c);
    const trial = change.action ? makeTrial(d.trial, c) : d.trial;
    if (F.isBeam(d)) return F.beamProgram(d, c, trial);
    const single = select && Number.isInteger(c.member);
    const members = d.world.members.map((m) => ({
      ...m,
      ...(c.forceSupport ? { surface: "user", support_fit_mm: undefined } : {}),
      model: change.edited
        ? tune(
            m.model,
            c,
            d.trial,
            d.world.family === "support" && !c.forceSupport,
          )
        : m.model,
    }));
    const world = {
      ...d.world,
      family: c.forceSupport ? "mechanics" : d.world.family,
      members: single ? [members[c.member]] : members,
      weights: single ? [1] : c.weights,
    };
    if (!select || change.edited || c.member !== "hybrid") {
      delete world.correction;
      delete world.drift;
    }
    return {
      format: "realityforge.world/1",
      units: "m",
      up: "z",
      trial,
      world,
      label: d.label,
      source: {
        label: d.source?.label,
        support_uncertain: !c.forceSupport && d.source?.support_uncertain,
        calibration_count: d.source?.calibration_count,
        sha256: d.source?.sha256,
        kind: change.simulation ? "intervention" : d.source?.kind,
        edited: change.edited,
        action: change.action,
        assumptions: change.edited
          ? { ...c, receipts: undefined }
          : d.source?.assumptions,
      },
    };
  }
  // An observed bit selects an ordered pair of actions. Each world can
  // move its readout independently by +/-bias. Cost predictions are fixed.
  // Evaluate all four corners per world because the risk of an action pair
  // is affine between the threshold knots. Include identical actions (skip).
  function protectedReading(w, cost, coordinates, noise = 6, bias = 12) {
    check(
      noise > 0 && bias >= 0 && coordinates.length,
      "Invalid comparator parameters",
    );
    const prior = Math.min(...cost.map((a) => dot(w, a)));
    let best = null,
      lowest = prior;
    for (const candidate of coordinates) {
      for (const th of candidate.read.flatMap((x) => [
        x - bias - noise,
        x - bias + noise,
        x + bias - noise,
        x + bias + noise,
      ])) {
        const low = candidate.read.map((v) =>
          clip(0.5 + (v - th - bias) / (2 * noise), 0, 1),
        );
        const high = candidate.read.map((v) =>
          clip(0.5 + (v - th + bias) / (2 * noise), 0, 1),
        );
        for (let no = 0; no < cost.length; no++)
          for (let yes = 0; yes < cost.length; yes++) {
            let risk = 0;
            for (let i = 0; i < w.length; i++) {
              const base = cost[no][i],
                d = cost[yes][i] - base;
              risk += w[i] * (base + d * (d > 0 ? high[i] : low[i]));
            }
            if (risk < lowest - 1e-9) {
              lowest = risk;
              best = {
                ...candidate,
                th,
                no,
                yes,
                value: prior - risk,
                bias,
                noise,
              };
            }
          }
      }
    }
    return best;
  }
  function plan(d, c, id) {
    const t = d.trial;
    check(!c.pins.length, "Remove extra pins before planning a reset.");
    check(!t.driver[1][id][0], "Choose a free landmark for the target.");
    check(grips(t).length, "Choose a world with an active grip.");
    check(
      t.driver.every((r) => r.every((cmd, i) => cmd[0] === t.driver[0][i][0])),
      "Planning requires a constant original grip set.",
    );
    const weights = c.weights,
      origin = t.start[1][id],
      goal = add(origin, [0, 0, c.goal / 1000]);
    const span = norm(sub(t.start[1][t.frame[0]], t.start[1][t.frame[1]]));
    const h = Math.round(clip(220 * span, 15, 85));
    const ttl = (t.driver.length - 2) * t.dt;
    const duration = Math.min(1.6, ttl) / ttl;
    const interventions = [
      ["Hold", 0, 0, 0],
      ["Lift", 0, 0, h],
      ["Lower", 0, 0, -h],
      ["Push", 0, h, 0],
      ["Pull", 0, -h, 0],
      ["Move right", h, 0, 0],
      ["Move left", -h, 0, 0],
      ["Sweep", 0, -h * 0.7, -h * 0.7],
    ];
    const plans = [],
      coordinates = [];
    let removed = 0;
    const ids = [
      ...new Set([
        id,
        t.chains[0][Math.floor(t.chains[0].length / 2)],
        ...t.chains.slice(1).map((a) => a.at(-1)),
      ]),
    ].filter((i) => !t.driver[1][i][0]);
    const trunk = t.chains[0];
    const reach = trunk
      .slice(1)
      .reduce(
        (sum, i, j) => sum + norm(sub(t.start[1][i], t.start[1][trunk[j]])),
        0,
      );
    for (const [title, x, y, z] of interventions) {
      const settings = {
        ...c,
        ...actionDefaults(),
        grip: c.grip,
        program: "reset",
        x: Math.round(x),
        y: Math.round(y),
        z: Math.round(z),
        start: 0,
        duration,
      };
      const job = experiment(d, settings, false);
      const last = job.trial.driver.at(-1);
      if (
        norm(sub(last[t.frame[0]].slice(1), last[t.frame[1]].slice(1))) >
        1.02 * reach
      ) {
        removed++;
        continue;
      }
      F.validate(job);
      const results = job.world.members.map((m) =>
        simulate(m.model, F.guided(job.trial, m)),
      );
      const paths = results.map((r) => r.xyz);
      const tail = Math.min(
        t.driver.length,
        Math.max(1, Math.round(0.12 / t.dt)),
      );
      const contact = results.map(({ flags, n }) => {
        let hit = 0;
        for (let j = flags.length - tail * n; j < flags.length; j += n)
          if (flags.slice(j, j + n).some((f) => f & 6)) hit++;
        return hit / tail;
      });
      const loss = paths.map((q) =>
        average(q.slice(-tail).map((p) => norm(sub(p[id], goal)) * 1000)),
      );
      const action = {
        title,
        settings,
        loss,
        contact,
        risk: dot(weights, loss),
      };
      plans.push(action);
      for (const mark of ids)
        for (const f of [0.36, 0.7, 1])
          for (const axis of [0, 1, 2]) {
            const frame = Math.min(
              t.driver.length - 1,
              1 + Math.round(f * duration * (t.driver.length - 2)),
            );
            coordinates.push({
              mark,
              frame,
              axis,
              action,
              read: paths.map((q) => q[frame][mark][axis] * 1000),
            });
          }
    }
    check(plans.length > 0, "No moves satisfy the chord-length screen.");
    const cost = plans.map((m) => m.loss),
      decision = blood(weights, cost);
    const rank = plans[decision.index];
    // Find a comparison under bounded uniform readout noise. Equivalent
    // forecasts have identical loss and likelihood, so splitting their mass
    // across duplicate labels leaves expected risk unchanged.
    let probe = null,
      gain = 1e-5;
    const noise = 6;
    for (const candidate of coordinates) {
      for (const th of candidate.read.flatMap((x) => [x - noise, x + noise])) {
        const p = candidate.read.map((v) =>
          clip(0.5 + (v - th) / (2 * noise), 0, 1),
        );
        const value = blood(weights, cost, p);
        if (value > gain + 1e-9) {
          gain = value;
          probe = { ...candidate, th, p, value };
        }
      }
    }
    const robust = protectedReading(weights, cost, coordinates, noise);
    const guard = F.safeguard(
      weights,
      cost,
      coordinates.map((c) => c.read),
    );
    check(
      guard.base === decision.index,
      "Planner tie disagreement. Recheck model weights.",
    );
    const conservative =
      guard.index < 0 ? null : { ...guard, ...coordinates[guard.index] };
    return {
      plans,
      coordinates,
      rank,
      probe,
      robust,
      conservative,
      decision,
      goal,
      removed,
      duration: duration * ttl,
    };
  }
  function dot(w, l) {
    return w.reduce((s, v, i) => s + v * l[i], 0);
  }
  function update(weights, likelihood) {
    const post = weights.map((w, i) => w * likelihood[i]);
    const sum = post.reduce((s, x) => s + x, 0);
    check(
      sum > 1e-9,
      "Reading outside all candidate predictions. Reconstruct with new observations.",
    );
    return post.map((x) => x / sum);
  }
  Object.assign(F, {
    grips,
    defaults,
    actionDefaults,
    changed,
    experiment,
    archive,
    plan,
    protectedReading,
    update,
  });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
