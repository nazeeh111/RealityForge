// Post-run diagnosis of a fixed library. All displayed bounds are recomputed
// from integer contrasts and feasible weights, independently of the optimizer.
(function (F) {
  "use strict";
  const D = 1000000,
    LIMIT = 100000000,
    { check, indices } = F;
  let api;
  async function initWitness(bytes) {
    api = (await WebAssembly.instantiate(bytes)).instance.exports;
  }
  function residualTable(trial, reference, paths) {
    const steps = trial.driver.length,
      count = trial.start[1].length,
      k = paths.length;
    check(
      k > 0 &&
        k <= 13 &&
        count > 0 &&
        count <= 96 &&
        steps > 2 &&
        steps <= 3000 &&
        steps * count <= 150000 &&
        reference?.length === steps &&
        paths.every((x) => x.length === steps),
      "Use a complete reference and matching forecasts.",
    );
    const width = 1 + 3 * k,
      rows = new Int32Array(steps * count * width),
      ticks = [],
      markers = [],
      start = trial.start;
    check(start.length === 2, "Missing the two initial poses.");
    let ptr = 0;
    for (let f = 2; f < steps; ++f) {
      for (let i = 0; i < count; ++i) {
        if (trial.driver[f][i][0]) continue;
        ticks.push(f);
        markers.push(i);
        rows[ptr++] = i;
        for (let d = 0; d < 3; ++d)
          for (const path of paths) {
            const u = Math.floor(
              (path[f][i][d] - reference[f][i][d]) * D + 0.5,
            );
            check(Math.abs(u) <= LIMIT, "Check the units and position range.");
            rows[ptr++] = u;
          }
      }
    }
    check(ptr > 0, "The recording needs at least one free point.");
    return { rows: rows.subarray(0, ptr), width, ticks, markers, k };
  }
  function lower(data, terms, drop = -1) {
    const { rows, k, width, markers } = data;
    let sum = 0;
    const dual = Array(k).fill(0);
    check(terms.length <= k, "Too many contrasts.");
    for (const [a, b, axis, share] of terms) {
      check(
        [a, b].every(
          (i) =>
            Number.isInteger(i) &&
            i >= 0 &&
            i < markers.length &&
            markers[i] !== drop,
        ) &&
          axis >= 0 &&
          axis < 3 &&
          share > 0 &&
          share <= D,
        "Invalid residual pair.",
      );
      sum += share;
      for (let j = 0; j < k; ++j) {
        const z = 1 + axis * k + j;
        dual[j] += share * (rows[a * width + z] - rows[b * width + z]);
      }
    }
    check(sum === (terms.length ? D : 0), "Unnormalized contrast.");
    return Math.max(0, Math.floor(Math.min(...dual) / (2 * D)) - 1);
  }
  function upper(data, weights, drop) {
    const { k, rows, width } = data;
    check(
      weights.length === k &&
        weights.every((w) => Number.isInteger(w) && w >= 0) &&
        weights.reduce((a, b) => a + b, 0) === D,
      "Invalid weights.",
    );
    const hi = [-Infinity, -Infinity, -Infinity],
      lo = [Infinity, Infinity, Infinity];
    for (let i = 0; i < rows.length; i += width) {
      if (rows[i] === drop) continue;
      for (let axis = 0; axis < 3; ++axis) {
        let v = 0;
        for (let j = 0; j < k; ++j)
          v += weights[j] * rows[i + 1 + axis * k + j];
        lo[axis] = Math.min(lo[axis], v);
        hi[axis] = Math.max(hi[axis], v);
      }
    }
    const widthUm = Math.max(...hi.map((x, i) => x - lo[i]));
    check(Number.isSafeInteger(widthUm), "No other point available.");
    return {
      bound: Math.ceil(widthUm / (2 * D)) + 1,
      registration: {
        shift_numerator: hi.map((v, d) => -v - lo[d]),
        raw_numerator: Math.max(...hi, ...lo.map((x) => -x)),
      },
    };
  }
  function witness(data, limit) {
    const { rows, width, ticks, markers, k } = data,
      n = ticks.length;
    check(
      api && Number.isInteger(limit) && limit >= 0 && limit <= LIMIT,
      "Use a tolerance in mm with up to three decimal places.",
    );
    const base = Number(api.__heap_base.value),
      out = base + rows.byteLength,
      want = out + 4 * (1 + 5 * k);
    if (want > api.memory.buffer.byteLength)
      api.memory.grow(Math.ceil((want - api.memory.buffer.byteLength) / 65536));
    new Int32Array(api.memory.buffer, base, rows.length).set(rows);
    const solve = (drop = -1, left = 0, right = n) => {
      const m = api.rf_witness(
        right - left,
        k,
        drop,
        base + 4 * left * width,
        out,
      );
      const ans = new Int32Array(api.memory.buffer, out, 1 + 5 * k);
      check(
        m >= 0 && m <= k && ans[0] === m,
        "Check sample mask and forecast sizes.",
      );
      const weights = Array.from(ans.slice(1, k + 1)),
        terms = [];
      for (let j = 0; j < m; ++j) {
        const i = 1 + k + 4 * j;
        terms.push([left + ans[i], left + ans[i + 1], ans[i + 2], ans[i + 3]]);
      }
      return { drop, weights, terms };
    };
    const fit = (drop = -1) => {
      const q = solve(drop);
      const a = lower(data, q.terms, drop),
        b = upper(data, q.weights, drop).bound;
      check(a <= b, "Inconsistent error bounds.");
      return { ...q, lower_um: a, upper_um: b };
    };
    const full = fit(),
      result = {
        registration: upper(data, full.weights, -1).registration,
        samples: n,
        models: k,
        limit_um: limit,
        full,
        without: [],
        time_proofs: [],
        burst_frames: 0,
      };
    if (full.lower_um <= limit) return result;
    const touched = (terms, array) =>
      terms.flatMap(([a, b]) => [array[a], array[b]]);
    if (new Set(markers).size > 1) {
      const ids = [...new Set(touched(full.terms, markers))].sort(
        (a, b) => a - b,
      );
      result.without = ids.map((i) => fit(i));
    }
    // Seek two contradictions far apart. A single corrupted interval would
    // have to hit both. Optimality of the chosen windows is unnecessary.
    for (const early of [true, false]) {
      let low = 0,
        high = ticks[n - 1] - ticks[0],
        terms = full.terms;
      while (low < high) {
        const span = Math.floor((low + high) / 2);
        let l = 0,
          r = n;
        if (early) {
          while (ticks[r - 1] > ticks[0] + span) --r;
        } else {
          while (ticks[l] < ticks[n - 1] - span) ++l;
        }
        const q = solve(-1, l, r);
        if (lower(data, q.terms) > limit) {
          high = span;
          terms = q.terms;
        } else low = span + 1;
      }
      result.time_proofs.push(terms);
    }
    const [early, late] = result.time_proofs.map((v) => touched(v, ticks));
    result.burst_frames = Math.max(
      1,
      Math.min(...late) - Math.max(...early) + 1,
    );
    return result;
  }

  function witnessCase(session) {
    check(
      session.observation && !F.isBeam(session),
      "Use a 3D reference with an editable cable.",
    );
    const { trial: t, observation: x } = session;
    check(
      x.length === t.driver.length &&
        t.driver.every((row, f) =>
          row.every(
            (d, i) => !d[0] || F.norm(F.sub(x[f][i], d.slice(1))) < 1e-7,
          ),
        ),
      "Recorded grips disagree with the imposed paths.",
    );
    check(
      t.start.every((row, f) =>
        row.every(
          (v, i) => !t.observed[f][i] || F.norm(F.sub(x[f][i], v)) < 1e-7,
        ),
      ),
      "The reference disagrees with the measured start.",
    );
    const results = F.replay(session);
    const paths = results.runs.map((r) => r.xyz);
    if (results.hybrid) paths.push(results.hybrid);
    const data = residualTable(session.trial, session.observation, paths);
    return { session, data, extra: !!results.hybrid };
  }

  function witnessPanel(box, session, { node, button, jump, save, example }) {
    const { data, extra } = witnessCase(session);
    const input = node("input");
    input.type = "number";
    input.min = "0";
    input.max = "100000";
    input.step = "0.001";
    input.value = "5";
    input.id = "witness-tolerance";
    const fields = node("div", null, "instrument-grid"),
      label = node("label", "Allowed miss per axis (mm)");
    label.append(input);
    const summary = node("div", null, "instrument-result");
    summary.setAttribute("aria-live", "polite");
    summary.id = "witness-report";
    const fmt = (x) => (x / 1000).toFixed(3),
      k = data.k;
    function display() {
      summary.replaceChildren();
      const limit = Number(input.value) * 1000;
      check(
        input.value.trim() !== "" && Math.abs(limit - Math.round(limit)) < 1e-7,
        "Use a tolerance in mm with up to three decimals.",
      );
      const report = witness(data, Math.round(limit)),
        r = report.full,
        e = report.limit_um;
      const fails = r.lower_um > e;
      const verdict = fails
        ? "Reweighting cannot explain this motion"
        : r.upper_um <= e
          ? "A fixed blend fits after translation"
          : "Close to the limit · unresolved";
      summary.append(
        node("h3", verdict),
        node(
          "p",
          "Best possible worst miss · " +
            fmt(r.lower_um) +
            " to " +
            fmt(r.upper_um) +
            " mm per axis across " +
            report.samples +
            " free point positions. " +
            "One set of weights and one shared 3D shift must work throughout.",
        ),
      );
      const stats = report.registration;
      summary.append(
        node(
          "p",
          "This blend needs an XYZ comparison shift of (" +
            stats.shift_numerator.map((v) => fmt(v / (2 * D))).join(", ") +
            ") mm. Before this shift its worst component misses by " +
            fmt(stats.raw_numerator / D) +
            " mm. The shift is unrestricted and changes only the comparison.",
        ),
        node(
          "p",
          "Only free reference samples can be discarded here. Starts, grip histories, calibration, timing and predictions stay fixed. A single tracking fault that changes any input can affect the entire trace.",
          "warning",
        ),
      );
      if (fails) {
        const removals = report.without;
        if (removals.length) {
          const fits = removals.filter((t) => t.upper_um <= e),
            possible = removals.filter((t) => t.lower_um <= e);
          const names = (items) => items.map((v) => "P" + v.drop).join(", ");
          const bottom = Math.min(
            r.lower_um,
            ...removals.map((x) => x.lower_um),
          );
          summary.append(
            node(
              "p",
              !possible.length
                ? "Removing any one free track still leaves at least " +
                    fmt(bottom) +
                    " mm. Check more than one track or revisit the model."
                : (fits.length
                    ? "Recheck " +
                      names(fits) +
                      ". Omitting any one of these markers permits a fit. "
                    : "") +
                    (possible.length > fits.length
                      ? "Unresolved exclusions · " +
                        names(possible.filter((t) => t.upper_um > e)) +
                        "."
                      : ""),
            ),
          );
        }
        const [early, late] = report.time_proofs.map((group) =>
          group.flatMap(([a, b]) => [data.ticks[a], data.ticks[b]]),
        );
        const a = Math.max(...early),
          b = Math.min(...late);
        if (b > a) {
          const t = session.trial,
            n = t.driver.length;
          const bar = node("div", null, "witness-time");
          bar.setAttribute("aria-hidden", "true");
          const band = node("div");
          band.style.left = (100 * a) / n + "%";
          band.style.width = (100 * (b - a + 1)) / n + "%";
          bar.append(band);
          summary.append(
            node("h3", "How long would a gap in the reference need to be?"),
            bar,
            node(
              "p",
              "One interval of bad free positions would have to include frames " +
                a +
                " through " +
                b +
                " · at least " +
                report.burst_frames +
                " frames (" +
                ((b - a) * t.dt).toFixed(3) +
                " s between endpoints). " +
                "This is a lower bound. The lab has not detected an outage.",
            ),
          );
        }
      }
      if (r.terms.length) {
        const details = node("details", null, "witness-pairs");
        details.open = true;
        details.append(
          node("summary", "Inspect the evidence"),
          node(
            "p",
            "These signed differences together give the lower bound. Choose a point to locate it. The main view keeps its current estimate, which may include a separate sensor history. The fitted blend is never applied.",
          ),
        );
        const locate = (i) =>
          button(
            "P" + data.markers[i] + " · frame " + data.ticks[i],
            () => jump(data.ticks[i], data.markers[i]),
            "quiet",
          );
        for (const [a, b, d, part] of [...r.terms].sort(
          (u, v) => v[3] - u[3],
        )) {
          const row = node("div", null, "witness-pair");
          row.append(
            node("strong", "XYZ"[d] + " · " + (part / 10000).toFixed(1) + "%"),
            locate(a),
            node("span", "−"),
            locate(b),
          );
          details.append(row);
        }
        summary.append(details);
      }
      const more = node("details");
      more.append(
        node("summary", "Which blend fits the upper bound?"),
        node(
          "p",
          r.weights
            .map(
              (w, i) =>
                (i === k - 1 && extra ? "Learned correction" : "M" + (i + 1)) +
                " " +
                (w / 10000).toFixed(2) +
                "%",
            )
            .join(" · "),
        ),
        node(
          "p",
          "This is a fit on the whole clip. The shift centers the range of residuals separately on each axis. A blend may violate the physics.",
        ),
      );
      for (const v of report.without)
        more.append(
          node(
            "p",
            "Without P" +
              v.drop +
              " · " +
              fmt(v.lower_um) +
              "–" +
              fmt(v.upper_um) +
              " mm.",
          ),
        );
      summary.append(
        more,
        button("Save private verification case", () =>
          save({ format: "realityforge.witness/1", session, report }),
        ),
        node(
          "p",
          "Includes fitted models, drives and the full reference. Keep this file private.",
        ),
      );
    }
    input.oninput = () =>
      summary.replaceChildren(node("p", "Recheck the new tolerance."));
    const run = () => {
      try {
        display();
      } catch (error) {
        summary.replaceChildren(node("p", error.message, "warning"));
      }
    };
    fields.append(label, button("Check tolerance", run, "wide primary"));
    box.append(
      node(
        "p",
        (example ? "Synthetic reference" : "Completed reference") +
          " · " +
          k +
          " forecasts. All saved mechanical members count, even at zero weight" +
          (extra ? ", plus one fixed learned estimate." : ".") +
          " The test excludes saved sensor histories and never retrains the fixed correction. The default 5 mm per coordinate is an assumption.",
      ),
      fields,
      summary,
      node(
        "p",
        "This uses the complete motion after prediction. It only tests these response curves, marker identities and timing. A failure does not identify its cause.",
        "warning",
      ),
    );
    run();
  }
  Object.assign(F, {
    initWitness,
    residualTable,
    witness,
    witnessCase,
    witnessPanel,
  });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
