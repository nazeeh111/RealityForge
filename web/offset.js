// Bounded sensor zero, shared by two moves made from the same reset.
// The user sees the range of predicted changes and any surviving models.
(function (F) {
  "use strict";
  const { check } = F;
  const tolerance = 1e-8;
  const rank = (x) => Number(x.toFixed(7));
  function smaller(a, b) {
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i];
    return false;
  }
  function viable(table, opts) {
    for (const v of [opts.width, opts.bias, opts.fee])
      check(
        Number.isFinite(v) && v >= 0 && v <= 1000,
        "Enter each limit between 0 and 1,000 mm.",
      );
    const active = table.prior.flatMap((x, i) => (x > 0 ? [i] : []));
    check(active.length >= 2, "Keep at least two active models to compare.");
    const loss = table.moves.map((m) =>
      m.distance.map((x, i) => x + opts.fee * m.contact[i]),
    );
    const best = table.prior.map((_, i) => Math.min(...loss.map((r) => r[i])));
    const regrets = loss.map((r) => r.map((x, i) => x - best[i]));
    const pairs = [];
    for (let i = 0; i < active.length; i++)
      for (let j = i + 1; j < active.length; j++) {
        const left = active[i],
          right = active[j];
        const d = Math.max(
          ...regrets.map((row) => Math.abs(row[left] - row[right])),
        );
        check(
          Number.isFinite(d) && d <= 1e6,
          "Check the scale and contact prices.",
        );
        pairs.push({ pair: [i, j], left, right, d });
      }
    return { active, regrets, pairs };
  }

  function enumerate(table, opts, pairs, count) {
    const before = Math.max(...pairs.map((p) => p.d)),
      tests = table.queries;
    const { width, bias } = opts;
    let current = null,
      best = null;
    function visit(indices) {
      let diameter = 0,
        remaining = 0,
        witness = null,
        sum = 0,
        radius = Infinity,
        total = 0;
      for (const { pair, left, right, d } of pairs) {
        const diffs = indices.map(
          (i) => tests[i].read[left] - tests[i].read[right],
        );
        const lo = Math.min(...diffs),
          hi = Math.max(...diffs);
        const r = Math.max((hi - lo) / 2, hi - 2 * bias, -lo - 2 * bias, 0) / 2;
        radius = Math.min(radius, r);
        total += r;
        if (2 * r > 2 * width + tolerance) continue;
        remaining++;
        sum += d;
        if (d <= diameter) continue;
        const centre = Math.max(-2 * bias, Math.min(2 * bias, (lo + hi) / 2));
        diameter = d;
        witness = {
          pair,
          offsets: [-centre / 2, centre / 2],
          values: indices.map(
            (i) => (tests[i].read[left] + tests[i].read[right]) / 2,
          ),
        };
      }
      const score = [diameter, sum, -radius, -total].map(rank);
      if (current === null || smaller(score, current)) {
        current = score;
        best = {
          indices,
          before,
          diameter,
          remaining,
          pairs: pairs.length,
          radius,
          witness,
        };
      }
    }
    for (let i = 0; i < tests.length; i++) {
      if (count === 1) visit([i]);
      else
        for (let j = i + 1; j < tests.length; j++)
          if (
            tests[i].move !== tests[j].move &&
            tests[i].axis === tests[j].axis
          )
            visit([i, j]);
    }
    check(best, "Two distinct reset moves and a shared axis are required.");
    return best;
  }

  function offsetRange(queries, values, opts, i) {
    let lo = -opts.bias,
      hi = opts.bias;
    for (let j = 0; j < 2; j++) {
      const v = values[j] - queries[j].read[i];
      lo = Math.max(lo, v - opts.width);
      hi = Math.min(hi, v + opts.width);
    }
    return lo <= hi + tolerance ? [lo, hi] : null;
  }

  function offsetResult(table, opts, values = null) {
    const { active, regrets, pairs } = viable(table, opts);
    const single = enumerate(table, opts, pairs, 1),
      pair = enumerate(table, opts, pairs, 2);
    const qs = pair.indices.map((i) => table.queries[i]);
    if (values !== null)
      check(
        Array.isArray(values) &&
          values.length === 2 &&
          values.every((v) => Number.isFinite(v) && Math.abs(v) <= 1e6),
        "Enter both absolute readings in mm.",
      );
    const retained =
      values === null
        ? active.slice()
        : active.filter((i) => offsetRange(qs, values, opts, i));
    let choice = null;
    if (retained.length) {
      regrets.forEach((r, move) => {
        const regret = Math.max(...retained.map((i) => r[i]));
        if (choice === null || rank(regret) < rank(choice.regret))
          choice = { move, regret };
      });
    }
    return { active, single, pair, retained, choice };
  }

  function offsetFile(table, options, answer = null) {
    const result = offsetResult(table, options, answer?.values ?? null);
    if (answer !== null) {
      check(
        ["example", "manual"].includes(answer.source) &&
          Array.isArray(answer.values),
        "Unknown reading source.",
      );
      if (answer.source === "example")
        check(
          result.active.includes(answer.model) &&
            result.pair.indices.every(
              (j, i) =>
                table.queries[j].read[answer.model] === answer.values[i],
            ),
          "This pair differs from the selected simulation.",
        );
    }
    return { format: "realityforge.offset/1", table, options, result, answer };
  }

  function offsetPanel(box, table, { node, button, preview, save }) {
    const form = node("div", null, "instrument-grid");
    const report = node("div", null, "instrument-result");
    report.id = "offset-summary";
    function field(parent, key, title, initial) {
      const lab = node("label", title),
        input = node("input");
      input.type = "number";
      input.id = "offset-" + key;
      input.step = "any";
      if (initial !== null) {
        input.min = "0";
        input.max = "1000";
        input.value = String(initial);
        input.oninput = draw;
      }
      lab.append(input);
      parent.append(lab);
      return input;
    }
    const bias = field(form, "bias", "Shared zero ± mm", 25);
    const width = field(form, "width", "Other errors ± mm", 2);
    const fee = field(form, "fee", "Contact penalty (mm)", 0);
    const fmt = (x) => x.toFixed(2),
      read = (x) => (x.value.trim() === "" ? NaN : Number(x.value));
    const title = (i) => table.moves[i].title;
    const name = (i) =>
      "Model " +
      (i + 1) +
      (table.supports[i] === "model"
        ? ""
        : " · " + (table.supports[i] === "none" ? "free" : table.supports[i]));
    const instructions = node("details");
    instructions.append(
      node("summary", "What does disagreement mean?"),
      node(
        "p",
        "Each move costs its final target miss plus the contact penalty times the fraction of final samples touching a modeled surface. Subtract the cheapest cost in each model. Disagreement is the largest remaining difference in these extra costs across the listed moves and compatible models.",
      ),
      node(
        "p",
        "The search minimizes the worst remaining disagreement. It checks every pair of distinct moves on one axis. All positive-weight models count equally as possibilities. The suggested move minimizes the worst extra cost among those left. This score omits the expense of the two tests.",
      ),
      node(
        "p",
        "Two tests share a constant offset. Each separate error allowance must include sensor noise, timing, imperfect reset and prediction error. Overlapping bars can still be separated using the absolute readings. The bounds apply only inside the modeled set.",
      ),
    );
    box.append(
      node(
        "p",
        "Repeat two different moves from the same reset. Measure P" +
          table.mark +
          " on the same axis each time. A fixed sensor offset cancels in the change.",
      ),
      form,
      report,
      instructions,
      node(
        "p",
        "Simulation only. Confirm reset repeatability, common zero, timing and physical limits independently. An unmodeled support can still fit both readings.",
        "warning",
      ),
    );
    let generation = 0;
    function draw() {
      const id = ++generation;
      report.replaceChildren();
      const live = () =>
        check(generation === id, "The design changed. Use the current pair.");
      try {
        const options = {
          bias: read(bias),
          width: read(width),
          fee: read(fee),
        };
        let file = offsetFile(table, options);
        const { active, single, pair } = file.result;
        const qs = pair.indices.map((i) => table.queries[i]),
          axis = "XYZ"[qs[0].axis];
        const initial = file;
        const base = file.result.choice;
        const better = pair.diameter < single.diameter - tolerance;
        report.append(
          node(
            "h3",
            better
              ? "Two moves reduce ambiguity"
              : "No smaller worst disagreement than one test",
          ),
          node(
            "p",
            "Before measuring " +
              fmt(pair.before) +
              " mm · best single " +
              fmt(single.diameter) +
              " mm · best pair " +
              fmt(pair.diameter) +
              " mm.",
          ),
          node(
            "p",
            pair.remaining +
              " of " +
              pair.pairs +
              " model pairs can still agree. Without readings, " +
              title(base.move) +
              " has at most " +
              fmt(base.regret) +
              " mm of extra cost within this menu.",
          ),
        );
        for (const [j, q] of qs.entries()) {
          const when = (q.frame * table.dt).toFixed(3);
          report.append(
            button(
              j + 1 + ". Preview " + title(q.move) + " · " + when + " s",
              () => {
                live();
                preview(q.move, q.frame);
              },
            ),
          );
        }
        report.append(
          node(
            "p",
            "Read absolute " +
              axis +
              " at frames " +
              qs[0].frame +
              " and " +
              qs[1].frame +
              " in separate runs. Reset between moves. Save the design before previewing.",
          ),
        );
        const chart = node("div", null, "offset-intervals");
        chart.append(node("strong", "Second minus first (mm)"));
        const changes = active.map((i) => qs[1].read[i] - qs[0].read[i]);
        const half = 2 * options.width,
          lo = Math.min(...changes) - half,
          span = Math.max(0.001, Math.max(...changes) + half - lo);
        for (const [j, i] of active.entries()) {
          const row = node("div", null, "offset-row"),
            rail = node("div", null, "offset-rail"),
            bar = node("div", null, "offset-bar");
          const value = changes[j],
            left = Math.min(99, (100 * (value - half - lo)) / span);
          bar.style.left = left + "%";
          bar.style.width =
            Math.min(100 - left, Math.max(1, (200 * half) / span)) + "%";
          rail.append(bar);
          row.append(
            node("span", name(i)),
            rail,
            node("span", fmt(value) + " ± " + fmt(half)),
          );
          chart.append(row);
        }
        report.append(chart);
        if (pair.witness) {
          const w = pair.witness;
          report.append(
            node(
              "p",
              "Hardest remaining pair. " +
                w.pair.map((j) => name(active[j])).join(" and ") +
                " could both give readings near " +
                w.values.map(fmt).join(" and ") +
                " mm. Their admissible offsets can differ.",
            ),
          );
        }
        const grid = node("div", null, "instrument-grid");
        const readings = qs.map((q, j) =>
          field(
            grid,
            "z" + j,
            (j === 0 ? "First " : "Second ") + axis + " (mm)",
            null,
          ),
        );
        const result = node("div");
        result.id = "offset-answer";
        result.setAttribute("aria-live", "polite");
        const controls = node("div", null, "instrument-grid");
        const menu = node("select");
        menu.id = "offset-hypothesis";
        const hint = node("label", "Simulate one model");
        for (const i of active) {
          const opt = node("option", name(i));
          opt.value = String(i);
          menu.append(opt);
        }
        menu.value = String(active[0]);
        hint.append(menu);
        controls.append(hint);
        const clear = () => {
          live();
          file = initial;
          result.replaceChildren();
          result.append(
            node("p", "No response applied. Saving now keeps the design only."),
          );
        };
        for (const e of readings) e.oninput = clear;
        menu.oninput = () => {
          for (const q of readings) q.value = "";
          clear();
        };
        function apply(simulated) {
          live();
          if (!simulated && file.answer?.source === "example") return;
          const model = Number(menu.value);
          const values = simulated
            ? qs.map((q) => q.read[model])
            : readings.map(read);
          file = initial;
          result.replaceChildren();
          if (simulated)
            for (const [j, r] of readings.entries())
              r.value = String(values[j]);
          file = offsetFile(
            table,
            options,
            simulated
              ? { values, source: "example", model }
              : { values, source: "manual" },
          );
          const { retained, choice } = file.result;
          result.append(
            node(
              "p",
              (simulated ? "Simulated · " : "Entered · ") +
                "Change " +
                fmt(values[1] - values[0]) +
                " mm",
            ),
          );
          if (!choice) {
            result.append(
              node(
                "p",
                "No compatible model. No move selected. Check the units, reset, sensor zero and missing supports.",
                "warning",
              ),
            );
            return;
          }
          result.append(
            node(
              "strong",
              retained.length + " of " + active.length + " models remain",
            ),
          );
          for (const i of retained) {
            const [a, b] = offsetRange(qs, values, options, i);
            result.append(
              node(
                "p",
                name(i) +
                  " · compatible zero " +
                  fmt(a) +
                  " to " +
                  fmt(b) +
                  " mm",
              ),
            );
          }
          result.append(
            node(
              "p",
              "After reset, " +
                title(choice.move) +
                " has at most " +
                fmt(choice.regret) +
                " mm extra cost within the surviving models. This does not bound the target miss.",
            ),
            button("Preview selected move", () => {
              live();
              preview(choice.move, table.steps - 1);
            }),
          );
        }
        controls.append(button("Simulate both readings", () => apply(true)));
        report.append(
          grid,
          button("Check the two readings", () => apply(false), "wide primary"),
          controls,
          result,
          button("Save paired test", () => {
            live();
            save(file);
          }),
        );
        clear();
      } catch (e) {
        report.append(node("p", e.message, "warning"));
      }
    }
    draw();
  }
  Object.assign(F, { offsetResult, offsetRange, offsetFile, offsetPanel });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
