// A repeat separates reset and grip-motion discrepancies by replaying the
// same frozen model at all four combinations. Free responses are score-only.
(function (F) {
  "use strict";
  const { check, add, sub, mul, norm, average } = F;
  function frozenProgram(d) {
    check(
      d?.format === "realityforge.world/1",
      "Select an editable 3D simulator.",
    );
    const q = {
      format: d.format,
      units: d.units,
      up: d.up,
      trial: d.trial,
      world: d.world,
      label: "Repeat forecast",
      source: {
        kind: "intervention",
        note: "Saved forecast inputs only. No observed suffix.",
      },
    };
    F.validate(q);
    const t = q.trial;
    check(
      t.driver.every((r) => r.every((v, j) => v[0] === t.driver[0][j][0])),
      "A repeat needs the same grips throughout.",
    );
    const grip = driven(t);
    check(
      grip.length >= 2 && grip.length < t.start[0].length,
      "Use at least two grips and one free point.",
    );
    return structuredClone(q);
  }
  const driven = (t) => t.driver[0].flatMap((r, i) => (r[0] ? [i] : []));
  function shifted(m, original, start) {
    const a = m.model;
    if (!a.latent?.[0]?.length) return m;
    const n = start[0].length;
    // A generated midpoint retains its inferred offset relative to its two
    // parents. Do not infer a new rest shape or refit the material here.
    const latent = a.latent.map((r, f) =>
      r.map((x, j) => {
        const i = n + j;
        const neighbors = [
          ...new Set(
            a.links.flatMap(([p, q, , , kind]) =>
              kind === 2 ? [] : p === i ? [q] : q === i ? [p] : [],
            ),
          ),
        ];
        check(
          neighbors.length === 2 && neighbors.every((h) => h < n),
          "A hidden point needs two visible parent points.",
        );
        const [l, h] = neighbors.map((k) => sub(start[f][k], original[f][k]));
        return add(x, mul(add(l, h), 0.5));
      }),
    );
    return { ...m, model: { ...a, latent } };
  }
  function repeatInputs(d, take) {
    const t = d.trial,
      n = t.start[0].length;
    check(
      take?.format === "realityforge.capture/1" &&
        take.units === "m" &&
        take.up === "z" &&
        typeof take.label === "string" &&
        take.label.trim() &&
        take.source &&
        typeof take.source === "object" &&
        !Array.isArray(take.source),
      "Choose a metric z-up capture with a label and source.",
    );
    check(
      JSON.stringify(t.chains) === JSON.stringify(take.chains) &&
        Array.isArray(take.grips) &&
        JSON.stringify([...take.grips].sort((a, b) => a - b)) ===
          JSON.stringify(driven(t)),
      "Check landmark IDs, branches and grip membership.",
    );
    check(
      take.xyz?.length === t.driver.length &&
        Number.isFinite(take.dt) &&
        Math.abs(take.dt - t.dt) <= 1e-7 &&
        Math.abs(take.dt - t.dt) * (t.driver.length - 1) <= t.dt / 10,
      "Use an equal frame count and synchronized clock. No time warping is applied.",
    );
    check(
      take.xyz.every(
        (r) =>
          Array.isArray(r) &&
          r.length === n &&
          r.every(
            (p) =>
              Array.isArray(p) &&
              p.length === 3 &&
              p.every((x) => Number.isFinite(x) && Math.abs(x) <= 100),
          ),
      ),
      "Use complete, finite points in metres. Check IDs and missing frames.",
    );
    return {
      start: take.xyz.slice(0, 2),
      driver: take.xyz.map((r) =>
        r.map((p, i) => (t.driver[0][i][0] ? [1, ...p] : [0, 0, 0, 0])),
      ),
    };
  }
  function exchange(base, other, reset, travel) {
    const t = base.trial;
    const start = reset ? other.start : t.start,
      path = travel ? other : t;
    const driver = path.driver.map((r, f) =>
      r.map((v, i) => {
        if (!v[0]) return [0, 0, 0, 0];
        if (f < 2) return [1, ...start[f][i]];
        if (reset === travel) return v;
        return [1, ...add(start[1][i], sub(v.slice(1), path.start[1][i]))];
      }),
    );
    return {
      ...base,
      trial: {
        ...t,
        start,
        driver,
        observed: reset ? start.map((row) => row.map(() => true)) : t.observed,
      },
      world: {
        ...base.world,
        members: base.world.members.map((m) =>
          reset ? shifted(m, t.start, start) : m,
        ),
      },
    };
  }
  function forecast(program) {
    const r = F.replay(F.validate(program));
    const y = r.hybrid || r.mean;
    check(
      y.every((p) => p.every((x) => x.every(Number.isFinite))),
      "Nonfinite repeat forecast.",
    );
    return y;
  }
  function compareRepeat(d, take) {
    const base = frozenProgram(d),
      t = base.trial;
    const boundary = repeatInputs(base, take);
    const levels = [
      [false, false],
      [true, false],
      [false, true],
      [true, true],
    ];
    const programs = levels.map(([s, m]) => exchange(base, boundary, s, m));
    const paths = programs.map(forecast);
    const grips = driven(t),
      free = t.driver[0].flatMap((v, i) => (v[0] ? [] : [i]));
    const starts = t.start.flatMap((r, k) =>
      r.map((x, j) => 1000 * norm(sub(x, boundary.start[k][j]))),
    );
    const absolute = t.start.flatMap((row, f) =>
        grips.map((i) => 1000 * norm(sub(row[i], boundary.start[f][i]))),
      ),
      travel = [];
    for (let f = 2; f < t.driver.length; f++)
      for (const i of grips) {
        const delta = (k) =>
          sub(t.driver[k][i].slice(1), boundary.driver[k][i].slice(1));
        absolute.push(1000 * norm(delta(f)));
        travel.push(1000 * norm(sub(delta(f), delta(1))));
      }
    const traces = paths.map((x) => F.errors(t, x, take.xyz));
    const scores = traces.map((x) => x.mean);
    const [a, b, c, h] = scores;
    const reset_mm = (a - b + (c - h)) / 2;
    const motion_mm = (a - c + (b - h)) / 2;
    const contributions = { reset_mm, motion_mm, remaining_mm: h };
    const interaction_mm = a - b - c + h;
    const averagePeak = traces[0].trace
      .slice(2)
      .reduce((k, v, i) => (v > traces[0].trace[k] ? i + 2 : k), 2);
    const maxList = (x) => x.reduce((m, z) => Math.max(m, z), 0);
    const lag = Math.max(1, Math.round(0.1 / t.dt));
    const edges = F.edges(t.chains);
    const details = paths.map((x, k) => {
      const err = x.map((r, f) =>
        r.map((v, i) => mul(sub(v, take.xyz[f][i]), 1000)),
      );
      let sum = 0,
        change = 0,
        worst = -1,
        point = -1,
        tick = -1;
      for (let f = 2; f < x.length; f++) {
        for (const [i, j] of edges) sum += norm(sub(err[f][i], err[f][j]));
        for (const i of free) {
          const e = norm(err[f][i]);
          if (e > worst) {
            worst = e;
            point = i;
            tick = f;
          }
          if (f >= lag + 2) change += norm(sub(err[f][i], err[f - lag][i]));
        }
      }
      return {
        mm: scores[k],
        edge_mm: sum / ((x.length - 2) * edges.length),
        change_mm:
          x.length > lag + 2
            ? change / ((x.length - lag - 2) * free.length)
            : null,
        late_mm: average(
          traces[k].trace.slice(2 + Math.floor(0.75 * (x.length - 2))),
        ),
        peak_mm: worst,
        point,
        tick,
      };
    });
    const report = {
      steps: t.driver.length,
      free,
      grips,
      lag,
      peak_frame: averagePeak,
      imputed: t.observed.flat().filter((v) => !v).length,
      start_max_mm: maxList(starts),
      grip_max_mm: maxList(absolute),
      travel_max_mm: maxList(travel),
      travel_mean_mm: average(travel),
      entries: details,
      contributions,
      interaction_mm,
    };
    return {
      packet: {
        format: "realityforge.repeat/1",
        program: base,
        capture: take,
        report,
      },
      traces,
      paths,
      actual: {
        ...programs[3],
        label: "Recorded boundary replay",
        observation: take.xyz,
        source: {
          ...take.source,
          note: "Retrospective reset and grip replay. Same model. No refit.",
        },
      },
    };
  }
  function repeatCapture(program, text, units) {
    if (units === "json") return JSON.parse(text);
    const csv = F.metricCSV(text);
    return F.toCapture(
      csv,
      "Local repeat",
      program.trial.chains.map((v) => v.join(",")).join("\n"),
      driven(program.trial).join(","),
      units === "m" ? 1 : units === "mm" ? 0.001 : 0,
    );
  }
  function missedGrip(doc) {
    // Retain the original simulated responses. Alter the intended command
    // only, for an explicit negative control with a known discrepancy.
    check(
      doc.source?.kind === "simulation" && doc.observation,
      "Use the original synthetic harness for this exercise.",
    );
    const plan = frozenProgram(doc),
      t = plan.trial;
    const grip = F.grips(t)[0];
    for (let f = 2; f < t.driver.length; f++) {
      const u = (f - 1) / (t.driver.length - 2);
      for (const j of grip)
        t.driver[f][j][3] += 0.04 * Math.sin(Math.PI * u) ** 2;
    }
    plan.source.note =
      "Synthetic control. 40 mm of vertical demand added to the first grip only.";
    const take = {
      format: "realityforge.capture/1",
      label: "Synthetic repeat",
      units: "m",
      up: "z",
      source: {
        kind: "simulation",
        note: "Original unaltered synthetic reference",
      },
      chains: t.chains,
      dt: t.dt,
      grips: driven(t),
      xyz: doc.observation,
    };
    const demo = compareRepeat(plan, take);
    demo.packet.program.source.note = plan.source.note;
    return demo;
  }
  function repeatPanel(box, result, { node, button, download, dialog }) {
    const { packet, paths, traces } = result,
      { report: r, capture, program } = packet;
    const t = program.trial;
    const synthetic =
      capture.source?.kind === "simulation" || !!capture.source?.synthetic;
    const format = (x) => Number(x).toFixed(2) + " mm";
    const signed = (v) => (v > 0 ? "+" : "") + format(v);
    const panel = node("div", null, "repeat-wrap");
    box.append(panel);
    const head = node("div", null, "repeat-intro");
    head.append(
      node(
        "strong",
        synthetic ? "Simulation exercise" : "Follow-up comparison",
      ),
      node(
        "span",
        r.free.length + " free points · " + (r.steps - 2) + " scored frames",
      ),
    );
    panel.append(head);
    if (synthetic && program.source.note?.includes("40 mm"))
      panel.append(
        node(
          "p",
          "The intended first grip path has 40 mm of extra lift. The simulated reference is unchanged.",
        ),
      );
    const grid = node("div", null, "repeat-grid");
    const viewer = node("div", null, "repeat-view");
    const modes = node("div", null, "repeat-choices");
    grid.append(viewer, modes);
    panel.append(grid);
    const canvas = node("canvas");
    canvas.tabIndex = 0;
    canvas.setAttribute(
      "aria-label",
      "Drag to orbit the predicted and repeated motion",
    );
    const badge = node("div", null, "repeat-key");
    badge.append(
      node("span", "Model"),
      node("span", synthetic ? "Synthetic reference" : "Follow-up"),
    );
    const slider = node("input");
    slider.type = "range";
    slider.min = "0";
    slider.max = String(r.steps - 1);
    slider.step = "1";
    slider.setAttribute("aria-label", "Repeat sample");
    slider.id = "repeat-time";
    const progress = node("div", null, "repeat-progress");
    let index = 0,
      frame = r.peak_frame,
      selected = r.entries[0].point,
      queue = 0;
    const rows = [],
      labels = [
        "Saved forecast",
        "New start only",
        "New travel only",
        "Both replaced",
      ];
    const id = node("span"),
      description = node("p", null, "repeat-detail");
    const view = new F.RigView(canvas, (event, i) => {
      if (event === "pick" && i >= 0 && i < t.start[0].length) {
        selected = i;
        paint();
      }
    });
    function stop() {
      if (queue) cancelAnimationFrame(queue);
      queue = 0;
      play.textContent = "Play";
    }
    function playNow() {
      if (queue) {
        stop();
        return;
      }
      if (frame === r.steps - 1) frame = 0;
      play.textContent = "Pause";
      let at = null;
      const initial = frame;
      function step(time) {
        if (!dialog.open || !panel.isConnected) {
          stop();
          return;
        }
        if (at === null) at = time;
        frame = Math.min(
          r.steps - 1,
          initial + Math.floor((time - at) / 1000 / t.dt),
        );
        paint();
        if (frame === r.steps - 1) stop();
        else queue = requestAnimationFrame(step);
      }
      queue = requestAnimationFrame(step);
    }
    const play = button("Play", playNow, "quiet");
    play.id = "repeat-play";
    const jump = button(
      "Largest miss",
      () => {
        stop();
        frame = r.entries[index].tick;
        selected = r.entries[index].point;
        paint();
      },
      "quiet",
    );
    progress.append(play, id, jump);
    slider.oninput = () => {
      stop();
      frame = Number(slider.value);
      paint();
    };
    viewer.append(canvas, badge, slider, progress);
    modes.append(node("h3", "Mean free-point error"));
    function paint() {
      slider.value = String(frame);
      rows.forEach((b, i) =>
        b.setAttribute("aria-pressed", String(i === index)),
      );
      id.textContent =
        (frame * t.dt).toFixed(3) +
        " s · " +
        (frame >= 2 ? format(traces[index].trace[frame]) : "Start");
      const pose = paths[index][frame],
        ref = capture.xyz[frame],
        e = r.entries[index];
      const err = norm(sub(pose[selected], ref[selected])) * 1000;
      description.textContent =
        "P" +
        selected +
        " now " +
        format(err) +
        (r.grips.includes(selected) ? " (grip)" : "") +
        ". Largest free miss " +
        format(e.peak_mm) +
        " at P" +
        e.point +
        ", frame " +
        e.tick +
        ". Last quarter " +
        format(e.late_mm) +
        ".";
      view.scene = {
        pose,
        ref,
        driven: r.grips,
        selected,
        edges: F.edges(t.chains),
        links: F.edges(t.chains),
        radius: program.world.members[0].model.settings[6],
        count: pose.length,
        floor: -1000,
        ball: [0, 0, 0, 0],
        edit: false,
        ensemble: [],
        bits: null,
        trail: null,
        show: {
          pred: true,
          ref: true,
          ensemble: false,
          grid: true,
          clamps: false,
          diff: true,
          nodes: true,
        },
      };
      view.draw();
    }
    labels.forEach((title, i) => {
      const el = button(
        null,
        () => {
          index = i;
          paint();
        },
        "repeat-choice",
      );
      el.append(node("span", title), node("strong", format(r.entries[i].mm)));
      rows.push(el);
      modes.append(el);
    });
    modes.append(description);
    view.fit(t, paths[0], [...paths.slice(1).flat(2), ...capture.xyz.flat()]);
    paint();
    const a = r.contributions;
    const notes = node("div", null, "repeat-breakdown");
    for (const [label, v] of [
      ["Start effect", signed(a.reset_mm)],
      ["Travel effect", signed(a.motion_mm)],
      ["Remaining", format(a.remaining_mm)],
    ]) {
      const g = node("div");
      g.append(node("span", label), node("strong", v));
      notes.append(g);
    }
    panel.append(notes);
    panel.append(
      node(
        "p",
        "Positive effects reduce error. Each averages both orders of replacing the starting poses and the relative grip travel. The remaining miss includes model and measurement errors. The four replays use the same parameters.",
      ),
    );
    const checkInput = node(
      "p",
      "Maximum start mismatch " +
        format(r.start_max_mm) +
        ". Maximum grip mismatch " +
        format(r.grip_max_mm) +
        " including the start, " +
        format(r.travel_max_mm) +
        " in travel alone.",
    );
    panel.append(checkInput);
    if (r.imputed)
      panel.append(
        node(
          "p",
          r.imputed +
            " point samples in the two starting poses were inferred in the plan. The start effect includes replacing those estimates.",
          "warning",
        ),
      );
    const recommendations = node("details");
    recommendations.append(
      node("summary", "What to check next"),
      node(
        "p",
        "Compare start and travel discrepancies with your measured repeatability. Verify timing, units and point identity before interpreting a large mismatch. If the discrepancy persists with both replacements, inspect the largest miss for a slip, an unmodeled support or lost tracking.",
      ),
      node(
        "p",
        "These are retrospective model substitutions. Negative values can occur when two errors cancel. They do not identify causes. Mixed paths may be physically infeasible. Hidden points keep their offset between parent points. Contacts and force are not measured here.",
      ),
    );
    const buttons = node("div", null, "repeat-actions");
    buttons.append(
      button(
        "Save private comparison",
        () => download(packet, "json", "repeat.private"),
        "primary",
      ),
      button(
        "Save measured replay",
        () => download(result.actual, "json", "measured-replay"),
        "quiet",
      ),
    );
    panel.append(
      recommendations,
      buttons,
      node(
        "p",
        "Both downloads include positions from the follow-up. Open the measured replay in the lab to try a different model.",
        "warning",
      ),
    );
    dialog.onclose = () => {
      stop();
      view.observer?.disconnect?.();
      view.scene = null;
      dialog.onclose = null;
    };
  }
  Object.assign(F, {
    frozenProgram,
    repeatInputs,
    exchange,
    compareRepeat,
    repeatCapture,
    missedGrip,
    repeatPanel,
  });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
