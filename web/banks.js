// A reset experiment under several plausible group weights and one common
// sensor offset. Neither selection nor the evidence file uses an outcome.
(function (F) {
  "use strict";
  const { check, clip } = F;
  let api;
  async function initBanks(bytes) {
    api = (await WebAssembly.instantiate(bytes)).instance.exports;
  }
  const sum = (a) => a.reduce((v, w) => v + w, 0);
  const dot = (a, b) => sum(a.map((q, i) => q * b[i]));
  const max = (a) => Math.max(...a);
  const min = (a) => Math.min(...a);
  const close = (x, y) => Math.abs(x - y) <= 1e-6;
  const row = (r, n) =>
    Array.isArray(r) && r.length === n && r.every(Number.isFinite);
  function runBanks(weights, loss, readings, width, bias, price) {
    check(api, "Load the comparison module.");
    const g = weights.length,
      a = loss.length,
      s = readings.length,
      n = weights[0]?.length;
    check(
      g > 0 &&
        g <= 12 &&
        a > 0 &&
        a <= 12 &&
        s > 0 &&
        s <= 256 &&
        n > 0 &&
        n <= 128 &&
        [...weights, ...loss, ...readings].every((v) => row(v, n)) &&
        [width, bias, price].every(Number.isFinite) &&
        price >= 0 &&
        price <= 1e6,
      "Check instrument inputs and groups.",
    );
    let next = (Number(api.__heap_base.value) + 7) & ~7;
    const arrays = [
      weights.flat(),
      loss.flat(),
      readings.flat(),
      Array(33).fill(0),
    ];
    const offsets = arrays.map((arr) => {
      const base = next;
      next += arr.length * 8;
      return base;
    });
    if (next > api.memory.buffer.byteLength)
      api.memory.grow(Math.ceil((next - api.memory.buffer.byteLength) / 65536));
    const buffers = offsets.map(
      (ptr, i) => new Float64Array(api.memory.buffer, ptr, arrays[i].length),
    );
    buffers.forEach((r, i) => r.set(arrays[i]));
    const result = api.rf_banks(n, g, a, s, width, bias, ...offsets);
    check(
      result === 0,
      "Cannot verify this comparison. Check the model weights, scale and instrument.",
    );
    const values = Array.from(buffers[3]);
    const [base, fixed, best, site, cut, no, yes, lower, upper] = values;
    const mix = values.slice(9, 9 + a),
      dual = values.slice(21, 21 + g);
    // Certify the free lottery and evaluate the exact displayed cut again.
    const w = weights.map((r) => r.map((x) => x / sum(r)));
    const ideal = weights[0].map((_, i) => min(loss.map((r) => r[i])));
    const gaps = loss.map((r) => r.map((x, i) => x - ideal[i]));
    const table = w.map((r) => gaps.map((x) => dot(x, r)));
    const fixedByGroup = table.map((r) => r[base]);
    check(
      values.every(Number.isFinite) &&
        min(mix) >= 0 &&
        min(dual) >= 0 &&
        close(sum(mix), 1) &&
        close(sum(dual), 1) &&
        close(max(fixedByGroup), fixed) &&
        close(upper, max(table.map((r) => dot(mix, r)))) &&
        close(upper, lower) &&
        close(
          lower,
          min(
            loss.map((_, i) =>
              dot(
                dual,
                table.map((r) => r[i]),
              ),
            ),
          ),
        ),
      "The comparison with a free lottery is inconclusive.",
    );
    let worst = fixedByGroup;
    if (site >= 0) {
      const z = readings[site];
      const d = [
        -bias,
        bias,
        ...z.flatMap((q) => [cut - q - width, cut - q + width]),
      ].filter((v) => Math.abs(v) <= bias);
      worst = w.map((r) =>
        max(
          d.map((b) =>
            dot(
              r,
              z.map((v, i) => {
                const p = clip(0.5 + (v + b - cut) / (2 * width), 0, 1);
                return (1 - p) * gaps[no][i] + p * gaps[yes][i];
              }),
            ),
          ),
        ),
      );
    }
    check(
      close(max(worst), best),
      "The requested threshold is numerically unreliable.",
    );
    const bound = min(
      loss.map((_, i) =>
        dot(
          dual,
          table.map((r) => r[i]),
        ),
      ),
    );
    const measure =
      site >= 0 &&
      Math.max(best, max(worst)) + price < Math.min(bound, lower) - 1e-7;
    return {
      base,
      fixed,
      best,
      site,
      cut,
      no,
      yes,
      lower,
      upper,
      mix,
      dual,
      measure,
      worst,
      risk: measure ? max(worst) + price : fixed,
    };
  }
  function probeTable(plan, doc, c, mark) {
    const t = doc.trial;
    const time = plan.duration;
    const moves = plan.plans.map(({ settings, title, loss, contact }) => ({
      title,
      delta: [settings.x, settings.y, settings.z],
      distance: loss,
      contact,
    }));
    const queries = plan.coordinates
      .filter((v) => v.mark === mark)
      .map((v) => ({
        move: plan.plans.indexOf(v.action),
        frame: v.frame,
        axis: v.axis,
        read: v.read,
      }));
    check(queries.length, "Choose an unpinned measurement point.");
    const tuned = F.experiment(doc, plan.plans[0].settings, false);
    const members = tuned.world.members.map((m) => {
      const { mass, links, bends, settings, latent } = m.model;
      return {
        model: { mass, links, bends, settings, latent: latent ?? null },
        tangent: !!m.tangent,
        surface: ["plane", "ball", "none", "both", "user"].includes(m.surface)
          ? m.surface
          : "model",
      };
    });
    const supports = members.map((m) => m.surface);
    const reset = {
      start: t.start,
      chains: t.chains,
      frame: t.frame,
      observed: t.observed,
      driver: t.driver.slice(0, 2),
      members,
    };
    return {
      reset,
      mark,
      goal: plan.goal.map((x) => x * 1000),
      dt: t.dt,
      steps: t.driver.length,
      grip: F.grips(t)[c.grip],
      duration: time,
      prior: [...c.weights],
      supports,
      moves,
      queries,
    };
  }
  function groups(data, scope) {
    const { prior, supports } = data;
    if (scope === "loaded")
      return { weights: [prior], names: ["Loaded weights"] };
    check(scope === "member" || scope === "support", "Unknown grouping");
    const keys = prior.map((_, i) =>
      scope === "member" ? "Model " + (i + 1) : supports[i],
    );
    const names = [...new Set(keys.filter((_, i) => prior[i] > 0))];
    const weights = names.map((name) => {
      const w = prior.map((v, i) => (keys[i] === name ? v : 0));
      return w.map((v) => v / sum(w));
    });
    return { weights, names };
  }
  function designProbe(table, options) {
    const { scope, width, bias, price, fee, restrict } = options;
    check(
      Number.isFinite(fee) && fee >= 0 && fee <= 1000,
      "Invalid contact cost.",
    );
    const { names, weights } = groups(table, scope);
    const costs = table.moves.map((r) =>
      r.distance.map((x, k) => x + fee * r.contact[k]),
    );
    const sites = table.queries.filter(
      (q) => restrict < 0 || restrict === q.move,
    );
    const policy = runBanks(
      weights,
      costs,
      sites.map((q) => q.read),
      width,
      bias,
      price,
    );
    return {
      format: "realityforge.instrument/1",
      table,
      options: { ...options },
      names,
      weights,
      policy,
      query: policy.site < 0 ? null : sites[policy.site],
      answer: null,
    };
  }
  function tryReading(file, value, source = "manual") {
    const { query, policy, table, options } = file;
    check(policy.measure && query, "The comparison selected a fixed move.");
    check(
      ["manual", "example"].includes(source) && Number.isFinite(value),
      "Provide a reading in mm.",
    );
    const compatible = query.read.some(
      (p, i) =>
        table.prior[i] > 0 &&
        Math.abs(p - value) <= options.width + options.bias + 1e-8,
    );
    return {
      source,
      value,
      move: compatible ? (value > policy.cut ? policy.yes : policy.no) : null,
    };
  }

  // All edits recompute the plan and invalidate any earlier answer.
  function instrumentPanel(box, table, { node, button, save, preview }) {
    const fmt = (v) => Number(v).toFixed(3);
    const options = node("div", null, "instrument-grid");
    const controls = {};
    function input(key, label, value, list) {
      const item = node("label", label);
      const el = node(list ? "select" : "input");
      if (list)
        for (const [v, title] of list) {
          const option = node("option", title);
          option.value = String(v);
          el.append(option);
        }
      else {
        el.type = "number";
        el.min = key === "width" ? "0.1" : "0";
        el.max = 1000;
        el.step = "any";
      }
      el.id = "probe-" + key;
      el.value = String(value);
      el.oninput = draw;
      controls[key] = el;
      item.append(el);
      options.append(item);
    }
    const grouped = new Set(table.supports).size > 1;
    input("scope", "Models to protect", grouped ? "support" : "member", [
      ["member", "Each model"],
      ...(grouped ? [["support", "Each support"]] : []),
      ["loaded", "Loaded weights"],
    ]);
    input("restrict", "Allowed test move", -1, [
      [-1, "All listed moves"],
      ...table.moves.map((m, j) => [j, m.title]),
    ]);
    input("width", "Uniform noise ± mm", 6);
    input("bias", "Zero error ± mm", 2);
    input("price", "Test + reset cost (mm)", 0);
    input("fee", "Contact penalty (mm)", 0);
    const summary = node("div", null, "instrument-result");
    summary.id = "probe-score";
    summary.setAttribute("aria-live", "polite");
    const note = node("details");
    note.append(
      node("summary", "How to read these numbers"),
      node(
        "p",
        "Each model pays its target miss plus a penalty times the fraction of final samples touching a plane or sphere. Distances use the final 120 ms, or the available samples. Contact flags come from the solver, including hidden points. No force is measured.",
      ),
      node(
        "p",
        "Subtract the best listed move for each model. Average that extra cost within each group, then take the worst group and instrument zero. We keep relative weights within a support and exclude zero weights. Loaded weights gives just one group.",
      ),
      node(
        "p",
        "The free lottery is a mathematical check. We never choose a move at random. A reading must beat that check after its cost, so random noise alone cannot justify a test. These are model estimates in mm of equivalent cost. They do not bound real misses.",
      ),
      node(
        "p",
        "Measure an absolute coordinate in the model frame. Use the exact threshold for a binary device or enter the numerical reading below. Account for alignment, timing and resolution in the noise or zero error. A new design discards the last answer.",
      ),
    );
    box.append(
      node(
        "p",
        "Choose a reset move for P" +
          table.mark +
          ". Test whether one coordinate of this point could justify a different choice.",
      ),
      options,
      summary,
      note,
      node(
        "p",
        "Simulation only. The test and the final move each start from the same two poses. Check physical reach, grip forces, clearance and reset repeatability separately.",
        "warning",
      ),
    );
    let generation = 0;
    function draw() {
      const version = ++generation;
      summary.replaceChildren();
      try {
        const params = {};
        for (const [name, el] of Object.entries(controls)) {
          if (name === "scope") {
            params.scope = el.value;
            continue;
          }
          const v = Number(el.value);
          check(
            el.value.trim() !== "" &&
              Number.isFinite(v) &&
              v <= (name === "restrict" ? table.moves.length - 1 : 1000) &&
              v >= (name === "width" ? 0.1 : name === "restrict" ? -1 : 0),
            "Use noise from 0.1 to 1,000 mm and other settings from 0 to 1,000.",
          );
          params[name] = v;
        }
        const file = designProbe(table, params),
          { policy: p, query: q } = file;
        const move = (i) => table.moves[i].title;
        const live = () =>
          check(generation === version, "This plan is out of date.");
        const show = (title, i, f) =>
          button(title, () => {
            live();
            preview(i, f);
          });
        const row = (label, v) => {
          const r = node("div", null, "rankrow");
          r.append(node("span", label), node("strong", fmt(v) + " mm"));
          summary.append(r);
        };
        summary.append(
          node(
            "h3",
            p.measure
              ? "Test before moving"
              : "Skip the test · " + move(p.base),
          ),
        );
        row("One move · " + move(p.base), p.fixed);
        row("Free lottery", p.upper);
        if (q) row("One reading + cost", p.best + params.price);
        if (!p.measure) {
          summary.append(
            node(
              "p",
              !q
                ? "No tested reading improves on the fixed move."
                : p.best >= p.lower - 1e-7
                  ? "The reading cannot beat a free random choice. Keep the fixed move."
                  : "The test costs at least as much as the supported saving.",
            ),
            show("Preview " + move(p.base), p.base, table.steps - 1),
          );
        } else {
          summary.append(
            node(
              "p",
              "Worst expected extra cost falls by " +
                fmt(p.lower - p.risk) +
                " mm even against a free lottery.",
            ),
            node(
              "strong",
              move(q.move) +
                " · P" +
                table.mark +
                " · " +
                "XYZ"[q.axis] +
                " at " +
                (q.frame * table.dt).toFixed(4) +
                " s",
            ),
            node(
              "p",
              "Frame " +
                q.frame +
                ". Above " +
                String(p.cut) +
                " mm choose " +
                move(p.yes) +
                ". Otherwise choose " +
                move(p.no) +
                ". Reset before either move.",
            ),
            show("Preview test at frame " + q.frame, q.move, q.frame),
          );
          const label = node(
            "label",
            "Absolute " + "XYZ"[q.axis] + " reading in mm",
          );
          const reading = node("input"),
            answer = node("div");
          reading.type = "number";
          reading.step = "any";
          reading.id = "probe-reading";
          reading.oninput = () => {
            file.answer = null;
            answer.replaceChildren();
          };
          label.append(reading);
          function apply(value, source) {
            live();
            reading.oninput();
            check(value.trim() !== "", "Enter an absolute position.");
            const r = tryReading(file, Number(value), source);
            file.answer = r;
            reading.value = value;
            if (r.move === null)
              answer.append(
                node(
                  "p",
                  "No model covers this reading. Withhold the move and check the setup.",
                  "warning",
                ),
              );
            else
              answer.append(
                node(
                  "p",
                  (source === "manual" ? "Manual entry" : "Simulated example") +
                    " · Reset, then " +
                    move(r.move) +
                    ". The preview shows the original mechanical mixture.",
                ),
                show("Preview chosen move", r.move, table.steps - 1),
              );
          }
          const j = table.prior.findIndex((w) => w > 0);
          summary.append(
            label,
            button(
              "Check reading",
              () => apply(reading.value, "manual"),
              "wide primary",
            ),
            button("Try simulated reading", () =>
              apply(String(q.read[j]), "example"),
            ),
            answer,
          );
        }
        summary.append(
          button("Save comparison", () => {
            live();
            save(file);
          }),
        );
      } catch (e) {
        summary.replaceChildren(node("p", e.message, "warning"));
      }
    }
    draw();
  }
  Object.assign(F, {
    initBanks,
    runBanks,
    probeTable,
    designProbe,
    tryReading,
    instrumentPanel,
  });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
