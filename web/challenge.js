// A common prediction can be tested even when no measurement separates
// models. Compare Y and Z changes from reset, keeping contrary evidence.
(function (F) {
  "use strict";
  const { check } = F,
    eps = 1e-8;
  const fmt = (x) => Number(x).toFixed(2);
  function activeModels(table) {
    return table.prior.flatMap((w, i) => (w > 0 ? [i] : []));
  }
  function challengeMove(table) {
    const active = activeModels(table);
    check(active.length > 0, "Restore a model before testing a support.");
    let chosen = null;
    for (const [j, m] of table.moves.entries()) {
      const q = table.queries[9 * j + 8];
      const drop =
        1000 * table.reset.start[1][table.mark][2] -
        Math.max(...active.map((i) => q.read[i]));
      if (!chosen || drop > chosen.drop + 1e-7)
        chosen = { move: j, drop, title: m.title };
    }
    return chosen;
  }
  function challengeLimits(table, trial) {
    const active = activeModels(table);
    let upper = Infinity;
    for (const i of active) {
      const m = table.reset.members[i],
        frame = F.guided(trial, m);
      let low = Infinity;
      for (const pose of [...trial.start, ...(m.model.latent || [])])
        for (const v of pose) low = Math.min(low, v[2]);
      for (const pose of frame.driver)
        for (const v of pose) if (v[0]) low = Math.min(low, v[3]);
      upper = Math.min(upper, 1000 * (low - m.model.settings[6]));
    }
    return { active, upper };
  }
  function discrepancies(values, change, tolerance) {
    const gap = values.map((row) =>
      Math.max(...row.map((x, j) => Math.abs(x - change[j]))),
    );
    return {
      gap,
      keep: gap.flatMap((v, i) => (v <= tolerance + eps ? [i] : [])),
    };
  }
  function supportCheck(table, trial, move, tolerance, level, change) {
    const { active, upper } = challengeLimits(table, trial);
    check(
      Number.isFinite(tolerance) && tolerance >= 0 && tolerance <= 1000,
      "Enter a bound from 0 to 1,000 mm per change.",
    );
    check(
      Number.isInteger(move) && move >= 0 && move < table.moves.length,
      "Select a diagnostic move.",
    );
    const example = change === null;
    if (example) level = Math.floor(upper - 2);
    check(
      level === null ||
        (Number.isFinite(level) &&
          Math.abs(level) <= 1e5 &&
          level <= upper + eps),
      "Plane conflicts with the starting shape or grip path. The highest screened level is " +
        fmt(upper) +
        " mm.",
    );
    const mark = table.mark,
      start = trial.start[1][mark];
    const [a, b] = table.queries.slice(9 * move + 7, 9 * move + 9),
      f = b.frame;
    const old = active.map((i) => [
      a.read[i] - 1000 * start[1],
      b.read[i] - 1000 * start[2],
    ]);
    const original = table.reset.members;
    const proposed = [],
      pred = [];
    let track = null;
    if (level !== null)
      for (const i of active) {
        const m = structuredClone(original[i]),
          s = m.model.settings;
        s[4] = Math.max(s[4], level / 1000);
        m.surface = s[7] > 0 ? "both" : "plane";
        const trace = F.simulate(m.model, F.guided(trial, m)).xyz;
        if (!track) track = trace;
        const p = trace[f][mark];
        pred.push([(p[1] - start[1]) * 1000, (p[2] - start[2]) * 1000]);
        proposed.push(m);
      }
    if (example) {
      check(
        original[active[0]].model.settings[4] * 1000 < level - eps,
        "The first model already has a floor this high. Try another movement or check the original models.",
      );
      change = pred[0];
    }
    check(
      Array.isArray(change) &&
        change.length === 2 &&
        change.every((v) => Number.isFinite(v) && Math.abs(v) <= 1e6),
      "Enter the two signed changes in mm.",
    );
    const before = discrepancies(old, change, tolerance);
    const after =
      level !== null ? discrepancies(pred, change, tolerance) : null;
    // Never duplicate an explanation if the proposed plane is already
    // below its current floor.
    const unchanged =
      level === null
        ? []
        : active.flatMap((i, j) =>
            original[i].model.settings[4] * 1000 >= level - eps ? [j] : [],
          );
    if (after) after.keep = after.keep.filter((i) => !unchanged.includes(i));
    const kept = before.keep.map((i) => [
      original[active[i]],
      table.prior[active[i]],
    ]);
    if (after)
      for (const i of after.keep)
        kept.push([proposed[i], table.prior[active[i]]]);
    const result = { active, upper, frame: f, before, after, unchanged };
    const file = {
      format: "realityforge.challenge/1",
      table,
      move,
      tolerance,
      plane_mm: level,
      answer: { source: example ? "example" : "manual", change },
      result,
    };
    let world = null;
    if (kept.length && kept.length <= 12) {
      const den = kept.reduce((s, k) => s + k[1], 0);
      world = {
        format: "realityforge.world/1",
        units: "m",
        up: "z",
        trial,
        label: example ? "Shelf simulation" : "Conditional support hypotheses",
        source: {
          kind: example ? "simulation" : "intervention",
          synthetic: example,
          support_uncertain: kept.length > 1,
          note: "Consistent with two changes from one reset, conditional on tolerances. The original fit weights are reused equally across support menus. These are not calibrated probabilities.",
        },
        world: {
          family: "support",
          members: kept.map((q) => q[0]),
          weights: kept.map((q) => q[1] / den),
        },
      };
      if (example) world.observation = track;
      F.validate(world);
    }
    return { world, file };
  }

  // Maximize separation of *two sets*, not separation of their means. Every
  // admitted shelf must clear every commanded point on the proposed reset.
  function followPlan(file, world, program) {
    const { table, result: r, plane_mm: level, tolerance } = file;
    const indices = r.after?.keep ?? [];
    if (!indices.length || !world) return null;
    const supports = world.world.members.slice(r.before.keep.length);
    const k = table.mark,
      zero = table.reset.start[1][k];
    let best = null;
    for (let j = 0; j < table.moves.length; j++) {
      if (j === file.move) continue;
      const t = program(j);
      if (level > challengeLimits(table, t).upper + eps) continue;
      const paths = supports.map(
        (m) => F.simulate(m.model, F.guided(t, m)).xyz,
      );
      for (const offset of [1, 4, 7]) {
        const [y, z] = table.queries.slice(9 * j + offset, 9 * j + offset + 2),
          f = y.frame;
        if (f < 2) continue;
        const old = r.active.map((i) => [
          y.read[i] - zero[1] * 1000,
          z.read[i] - zero[2] * 1000,
        ]);
        const added = paths.map((track) => [
          (track[f][k][1] - zero[1]) * 1000,
          (track[f][k][2] - zero[2]) * 1000,
        ]);
        let gap = Infinity,
          pair;
        for (const [a, u] of old.entries())
          for (const [b, v] of added.entries()) {
            const d = Math.max(Math.abs(u[0] - v[0]), Math.abs(u[1] - v[1]));
            if (d < gap - 1e-7) pair = [a, b];
            gap = Math.min(d, gap);
          }
        if (!best || gap > best.gap + 1e-7)
          best = {
            move: j,
            frame: f,
            gap,
            disjoint: gap > 2 * (tolerance + eps),
            pair,
            old,
            added,
          };
      }
    }
    return best;
  }
  function followAnswer(file, world, change) {
    const { result: r, next: q, tolerance, answer } = file;
    check(q && world, "Choose a new movement before comparing readings.");
    const example = answer.source === "example";
    if (example) {
      check(
        change === null,
        "Use a separate reset with the same simulated model.",
      );
      change = q.added[r.after.keep.indexOf(0)];
    }
    check(
      Array.isArray(change) &&
        change.length === 2 &&
        change.every((v) => Number.isFinite(v) && Math.abs(v) <= 1e6),
      "Use two signed changes in mm from the new reset.",
    );
    const old = discrepancies(q.old, change, tolerance).keep;
    const added = discrepancies(q.added, change, tolerance).keep;
    const live = [
      ...r.before.keep
        .map((a, i) => (old.includes(a) ? i : -1))
        .filter((i) => i >= 0),
      ...added.map((i) => r.before.keep.length + i),
    ];
    const follow = { source: answer.source, change, old, added, live };
    if (!live.length) return { file: { ...file, follow }, world: null };
    const kept = live.map((i) => world.world.weights[i]),
      mass = kept.reduce((a, b) => a + b, 0);
    const updated = {
      ...world,
      world: {
        ...world.world,
        members: live.map((i) => world.world.members[i]),
        weights: kept.map((w) => w / mass),
      },
      source: {
        ...world.source,
        support_uncertain: live.length > 1,
        note: "Compatible with changes on two different reset movements. The displayed trial is the first movement. Surviving weights are assumptions, not calibrated probabilities.",
      },
    };
    F.validate(updated);
    return { file: { ...file, follow }, world: updated };
  }

  // A pair of predictions in the same coordinates. Never synthesize an
  // observation for this preview or replace the user's current session.
  function followScene(holder, file, world, program, { node, button }) {
    const q = file.next,
      t = program(q.move),
      r = file.result,
      mark = file.table.mark;
    const old = file.table.reset.members[r.active[q.pair[0]]],
      changed = world.world.members[r.before.keep.length + q.pair[1]];
    const trace = (m) => F.simulate(m.model, F.guided(t, m)).xyz;
    const a = trace(old),
      b = trace(changed);
    const viewer = node("div", null, "repeat-view"),
      canvas = node("canvas"),
      slider = node("input"),
      label = node("p");
    slider.id = "follow-frame";
    slider.type = "range";
    slider.min = "1";
    slider.step = "1";
    slider.max = String(t.driver.length - 1);
    slider.setAttribute(
      "aria-label",
      "Compare predictions at a different time",
    );
    canvas.tabIndex = 0;
    canvas.setAttribute(
      "aria-label",
      "Two predicted shapes. Drag or use arrow keys to orbit.",
    );
    const links = F.edges(t.chains);
    const view = new F.RigView(canvas, () => {});
    viewer.append(
      canvas,
      slider,
      label,
      button("Return to test frame", () => paint(q.frame)),
    );
    holder.append(viewer);
    view.fit(t, b, a.flat());
    const ball = changed.model.settings.slice(7, 11);
    // The plane occludes an obstacle wholly below its surface.
    if (ball[3] + ball[0] <= changed.model.settings[4]) ball[0] = 0;
    function paint(f) {
      slider.value = String(f);
      const d = 1000 * F.norm(F.sub(b[f][mark], a[f][mark]));
      label.textContent =
        "Frame " +
        f +
        " · P" +
        mark +
        " · " +
        fmt(d) +
        " mm apart in 3D. Drag to orbit.";
      view.scene = {
        pose: b[f],
        ref: a[f],
        driven: t.driver[f].flatMap((v, i) => (v[0] ? [i] : [])),
        selected: mark,
        edges: links,
        links,
        radius: changed.model.settings[6],
        count: a[f].length,
        floor: changed.model.settings[4],
        ball,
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
    slider.oninput = () => paint(Number(slider.value));
    paint(q.frame);
    return () => {
      view.observer?.disconnect?.();
      view.scene = null;
    };
  }

  function challengePanel(
    box,
    table,
    { node, button, save, preview, program, dialog, automatic = false },
  ) {
    const selection = challengeMove(table),
      controls = node("div", null, "instrument-grid");
    const move = node("select");
    move.id = "challenge-move";
    for (const [i, m] of table.moves.entries()) {
      const opt = node("option", m.title);
      opt.value = String(i);
      move.append(opt);
    }
    move.value = String(selection.move);
    const lab = node("label", "Reset movement");
    lab.append(move);
    controls.append(lab);
    function field(label, id, value = "") {
      const item = node("label", label),
        input = node("input");
      input.id = "challenge-" + id;
      input.type = "number";
      input.step = "any";
      input.value = value;
      item.append(input);
      controls.append(item);
      return input;
    }
    const bound = field("Tolerance ± mm per change", "bound", "10");
    const y = field("Y change (mm)", "y"),
      z = field("Z change (mm)", "z");
    const plane = field("Optional plane Z (mm)", "plane");
    const advice = node("p"),
      summary = node("div", null, "instrument-result");
    summary.id = "challenge-result";
    summary.setAttribute("aria-live", "polite");
    const number = (v) => (v.value.trim() === "" ? NaN : Number(v.value));
    const hint = () => {
      const q = table.queries[9 * Number(move.value) + 8];
      advice.textContent =
        "P" +
        table.mark +
        " · subtract frame 1 from frame " +
        q.frame +
        " (" +
        (q.frame * table.dt).toFixed(3) +
        " s) on each axis. Include both measurement errors, setup variation and model error in the tolerance.";
    };
    let dispose = null;
    const clear = () => {
      dispose?.();
      dispose = null;
    };
    dialog.onclose = () => {
      clear();
      dialog.onclose = null;
    };
    const reset = () => {
      clear();
      summary.replaceChildren();
      hint();
    };
    let example = false;
    const fresh = () => {
      example = false;
      y.value = "";
      z.value = "";
      plane.value = "";
      reset();
    };
    move.oninput = fresh;
    for (const input of [bound, y, z, plane])
      input.oninput = () => {
        example = false;
        reset();
      };
    const label =
      selection.drop > 0
        ? "The default motion gives the largest predicted drop even in the highest active model."
        : "No listed move lowers the point in every active model. Use the comparison only as a diagnostic.";
    const attempt = (destination, fn) => {
      try {
        fn();
      } catch (error) {
        destination.replaceChildren(node("p", error.message, "warning"));
        destination.scrollIntoView?.({ block: "nearest" });
      }
    };
    const follow = (file, world) => {
      const q = file.next,
        r = file.result;
      if (!q) {
        if (world && r.after?.keep.length)
          summary.append(
            node(
              "p",
              "No other move clears the proposed plane in the reset screen.",
            ),
          );
        return;
      }
      const title = table.moves[q.move].title,
        showChange = ([y, z]) => "ΔY " + fmt(y) + ", ΔZ " + fmt(z) + " mm",
        i = r.active[q.pair[0]] + 1,
        j = r.active[r.after.keep[q.pair[1]]] + 1;
      summary.append(
        node("h3", "Check a different move"),
        node(
          "p",
          title +
            " · P" +
            table.mark +
            " · frame " +
            q.frame +
            " (" +
            (q.frame * table.dt).toFixed(3) +
            " s). Subtract frame 1 again after reset.",
        ),
        node(
          "p",
          "The closest original and compatible plane predictions differ by " +
            fmt(q.gap) +
            " mm on their most different axis. " +
            (q.disjoint
              ? "Their possible readings do not overlap at this tolerance."
              : "Even the best listed repeat permits overlap at this tolerance."),
        ),
        node(
          "p",
          "Two predictions · original M" +
            i +
            " in orange (" +
            showChange(q.old[q.pair[0]]) +
            "), plane M" +
            j +
            " in teal (" +
            showChange(q.added[q.pair[1]]) +
            "). The surfaces shown belong to the teal model.",
        ),
      );
      dispose = followScene(summary, file, world, program, { node, button });
      const outcome = node("div");
      outcome.id = "follow-result";
      outcome.setAttribute("aria-live", "polite");
      const saveBoth = (change) => {
        outcome.replaceChildren();
        const next = followAnswer(file, world, change),
          ans = next.file.follow;
        outcome.append(
          node(
            "p",
            (example
              ? "Simulated repeat from the same plane model. "
              : "Entered repeat. ") +
              "Y " +
              fmt(ans.change[0]) +
              " mm · Z " +
              fmt(ans.change[1]) +
              " mm. This repeat fits " +
              ans.old.length +
              " original and " +
              ans.added.length +
              " plane predictions.",
          ),
        );
        outcome.append(
          node(
            "h3",
            ans.live.length
              ? ans.live.length + " compatible across both moves"
              : "No common explanation",
          ),
        );
        if (next.world)
          outcome.append(
            button(
              "Save world after both checks",
              () => save(next.world, "rechecked-world"),
              "wide primary",
            ),
          );
        else
          outcome.append(
            node(
              "p",
              "Withhold the update. Recheck the reset, survey and measurement error.",
            ),
          );
        outcome.append(
          button("Save both checks", () => save(next.file, "both-checks")),
        );
      };
      if (example)
        summary.append(button("Simulate this repeat", () => saveBoth(null)));
      else {
        const fields = node("div", null, "instrument-grid");
        const values = ["Y", "Z"].map((a) => {
          const l = node("label", a + " change on repeat (mm)"),
            e = node("input");
          e.type = "number";
          e.step = "any";
          e.id = "follow-" + a.toLowerCase();
          e.oninput = () => outcome.replaceChildren();
          l.append(e);
          fields.append(l);
          return e;
        });
        summary.append(
          fields,
          button("Check independent repeat", () =>
            attempt(outcome, () => saveBoth(values.map(number))),
          ),
        );
      }
      summary.append(outcome);
    };

    const render = (simulate) => {
      reset();
      if (simulate) fresh();
      const j = Number(move.value),
        trial = program(j);
      const { world, file } = supportCheck(
        table,
        trial,
        j,
        number(bound),
        plane.value.trim() === "" ? null : number(plane),
        simulate ? null : [number(y), number(z)],
      );
      file.next = followPlan(file, world, program);
      example = simulate;
      const r = file.result,
        old = r.before.keep.length;
      if (example) {
        summary.append(
          node(
            "p",
            "Synthetic follow-up. A plane at " +
              fmt(file.plane_mm) +
              " mm was added to the first active model. Its height was supplied to the check. No recording was changed.",
          ),
        );
      } else
        summary.append(
          node(
            "p",
            "Entered displacement. Verify timing, coordinates and reset independently.",
          ),
        );
      const change = file.answer.change;
      summary.append(
        node(
          "h3",
          old
            ? "Original models still possible"
            : "Outside every original model",
        ),
        node(
          "p",
          "Y " +
            fmt(change[0]) +
            " mm · Z " +
            fmt(change[1]) +
            " mm. The closest original response misses by " +
            fmt(Math.min(...r.before.gap)) +
            " mm on its worse axis.",
        ),
      );
      const listing = (group) =>
        group.keep.map((i) => "M" + (1 + r.active[i])).join(", ") || "none";
      summary.append(node("p", "Original matches · " + listing(r.before)));
      if (r.after)
        summary.append(
          node(
            "p",
            "With plane · " +
              listing(r.after) +
              " · closest miss " +
              (r.unchanged.length === r.active.length
                ? "unavailable"
                : fmt(
                    Math.min(
                      ...r.after.gap.filter((_, i) => !r.unchanged.includes(i)),
                    ),
                  ) + " mm") +
              ".",
          ),
        );
      if (r.unchanged.length)
        summary.append(
          node(
            "p",
            r.unchanged.length +
              " existing floors are at or above this plane. Identical alternatives are counted only once.",
          ),
        );
      if (!old)
        summary.append(
          node(
            "p",
            r.after?.keep.length
              ? "The added plane can explain the reading. Other causes remain possible. Validate on a separate movement."
              : "Check marker identity, clocks, grip slip and the fixture survey. No listed explanation fits. A failed check alone cannot identify contact.",
            "warning",
          ),
        );
      if (world)
        summary.append(
          button(
            "Save compatible 3D world",
            () => save(world, "surviving-world"),
            "wide primary",
          ),
        );
      else if (old || r.after?.keep.length)
        summary.append(
          node(
            "p",
            "More than twelve models remain. Save the check to review all matches.",
          ),
        );
      summary.append(
        button("Save support check", () => save(file, "support-check")),
      );
      follow(file, world);
      summary.scrollIntoView?.({ block: "start" });
    };
    box.append(
      node(
        "p",
        "Could every model miss the same contact? Check the lateral and vertical changes of one point against all active models. A constant zero on either axis cancels. " +
          label,
      ),
      controls,
      advice,
      button(
        "Check entered changes",
        () => attempt(summary, () => render(false)),
        "wide primary",
      ),
      button("Try a hidden shelf", () => attempt(summary, () => render(true))),
      button("Preview the original move", () => {
        const j = Number(move.value);
        preview(j, table.queries[9 * j + 8].frame);
      }),
      summary,
    );
    const note = node("details");
    note.append(
      node("summary", "What the shelf test assumes"),
      node(
        "p",
        "The simulation places a plane at least 2 mm below the lowest initial surface or imposed grip path. A pre-existing higher floor stays in place. For a real test, enter an independent survey height in the model frame. Leave the field empty to check only the originals.",
      ),
      node(
        "p",
        "M1, M2 and the other numbers refer to the original model order. The compatible world keeps the passing alternatives and rescales their original weights. The repeat compares every original model against the passing plane models. Both measurements must agree to keep an explanation. Those weights are assumptions. The simulated example includes a generated reference. Entered readings alone do not generate a recording.",
      ),
    );
    box.append(
      note,
      node(
        "p",
        "Simulation and recorded comparisons only. The proposal does not check actuator loads or safe motion. A match does not exclude an unseen obstacle.",
        "warning",
      ),
    );
    hint();
    if (automatic) attempt(summary, () => render(true));
  }
  Object.assign(F, {
    followPlan,
    followScene,
    followAnswer,
    challengeMove,
    challengeLimits,
    supportCheck,
    challengePanel,
  });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
