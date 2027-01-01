(function (F) {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const $all = (s) => [...document.querySelectorAll(s)];
  const { add, sub, norm, clip, edges, average, check } = F;
  const drawings = {
    folder: "M3 7V5a2 2 0 012-2h5l3 3h6a2 2 0 012 2v2M2 10h20l-3 10H4z",
    export: "M4 15v5h16v-5 M12 16V3m-5 5 5-5 5 5",
    help: "M21 12a9 9 0 11-18 0 9 9 0 1118 0M9 9a3 3 0 116 0c0 2-3 2-3 5m0 3v.2",
    close: "M6 6l12 12M18 6 6 18",
    layers: "M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5",
    undo: "M4 10h11a5 5 0 010 10h-4M9 5l-5 5 5 5",
    reset: "M3 4v6h6 M3 10a9 9 0 119 11 9 9 0 01-8-5",
    compare: "M8 4h12v12M4 8h12v12H4zM10 8v12",
    shield: "M12 2l8 3v7c0 5-4 8-8 10-4-2-8-5-8-10V5zM8.6 12l2 2 4.7-5",
    pin: "M9 3h6v3l2 5 2 2v1H5v-1l2-2 2-5zM12 14v8",
    info: "M21 12a9 9 0 11-18 0 9 9 0 1118 0M12 11v6m0-10v.2",
    eye: "M2 12q10-16 20 0-10 16-20 0M15 12a3 3 0 11-6 0 3 3 0 116 0",
    off: "M3 3l18 18M9 5q7-2 13 7l-3 4M5 8l-3 4q6 9 13 7M10 10q-2 4 4 4",
    minus: "M5 12h14",
    plus: "M5 12h14M12 5v14",
    fit: "M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5",
    rewind: "M5 5v14M19 5v14L8 12z",
    step: "M19 5v14M5 5v14l11-7z",
    play: "M7 4l12 8-12 8z",
    pause: "M8 5v14M16 5v14",
    repeat:
      "M19 8H7a4 4 0 00-4 4v2m13-9 3 3-3 3M5 16h12a4 4 0 004-4v-2M8 13l-3 3 3 3",
    target:
      "M21 12a9 9 0 11-18 0 9 9 0 1118 0M16 12a4 4 0 11-8 0 4 4 0 118 0M12 12h.1",
    down: "M4 15v5h16v-5M12 3v13m-5-5 5 5 5-5",
    chart: "M3 4v16h18M6 15l5-7 4 4 6-8",
  };
  const svg = (id) =>
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' +
    drawings[id] +
    '"/></svg>';
  const set = (id, text) => {
    $(id).textContent = text;
  };
  const node = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text != null) e.textContent = text;
    if (cls) e.className = cls;
    return e;
  };
  const button = (label, action, kind = "wide") => {
    const b = node("button", label, kind);
    b.onclick = () => safe(action);
    return b;
  };
  function notice(message, err = false) {
    const e = $("notice");
    e.textContent = message;
    e.hidden = false;
    e.style.background = err ? "#852f21" : "";
    clearTimeout(notice.timer);
    notice.timer = setTimeout(() => (e.hidden = true), err ? 8500 : 3400);
  }
  function safe(fn) {
    try {
      const r = fn();
      if (r && r.catch) r.catch((e) => notice(e.message, true));
    } catch (e) {
      notice(e.message, true);
    }
  }
  $all("[data-ico]").forEach((b) =>
    b.insertAdjacentHTML("afterbegin", svg(b.dataset.ico)),
  );
  let doc,
    c,
    job,
    result,
    frame = 0,
    pos = 0,
    playing = false,
    last = 0,
    selected = 0,
    tab = "model",
    history = [],
    show = {},
    trace = [],
    foot = "",
    angle = "3d",
    motionRequest = 0,
    queue = 0,
    activePlan = null,
    shot = null;
  const view = new F.RigView($("view"), (event, i, delta) => {
    if (event === "pick") pick(i);
    if (event === "drag") {
      const grip = F.grips(doc.trial).findIndex((group) => group.includes(i));
      if (grip < 0) return;
      stop();
      commit({
        grip,
        profile: "ramp",
        start: 0,
        duration: 0.5,
        x: Math.round(delta[0] * 1000),
        y: Math.round(delta[1] * 1000),
        z: Math.round(delta[2] * 1000),
      });
      seek(Math.max(frame, Math.ceil(doc.trial.driver.length * 0.6)));
      panel("action");
    }
  });
  const loaded = () => F.isBeam(doc);
  const isSim = () =>
    doc.source?.kind === "simulation" || !!doc.source?.synthetic;
  const total = () => doc.trial.driver.length;
  const dt = () => doc.trial.dt;
  const fmt = (x) => x.toFixed(1);
  const at = (x) => String(Math.round(x * 1000));

  const optimal = () => c.member === "hybrid" && result.hybrid;
  const archive = () => F.archive(doc, c);
  const tracePoints = () =>
    c.member === "scan" ? result.scan : archive() || optimal() || result.mean;
  function attachReadings(d, group) {
    if (d.scan && d.arrivals) {
      const { estimate, ...reading } = F.arrivalEstimate(d, group.hybrid);
      group.scan = estimate;
      group.delivery = reading;
    } else if (d.scan && (d.observation || d.stream)) {
      group.scan = F.scanEstimate(
        d.trial,
        d.scan,
        d.world.rest,
        group.hybrid,
        F.scanPackets(d),
      );
    }
  }
  function studyCenter() {
    const t = doc.trial,
      m = doc.monitor;
    if (!m) return F.referenceMarker(t);
    const path = t.chains[0],
      s = [0];
    for (let j = 1; j < path.length; j++)
      s.push(
        s.at(-1) + norm(sub(t.start[1][path[j]], t.start[1][path[j - 1]])),
      );
    const center = s.at(-1) / 2;
    return (
      path
        .filter((i) => m.score_ids.includes(i))
        .sort(
          (a, b) =>
            Math.abs(s[path.indexOf(a)] - center) -
            Math.abs(s[path.indexOf(b)] - center),
        )[0] ?? m.score_ids[0]
    );
  }
  $("scanLog").onchange = async (e) => {
    const file = e.target.files?.[0],
      original = doc;
    e.target.value = "";
    if (!file) return;
    try {
      check(file.size <= 512000, "Supply a schedule under 500 KiB.");
      const input = await file.text();
      check(
        doc === original && doc.scan && !F.changed(doc, c).edited,
        "Restore the unedited sensor program before adding a log.",
      );
      const next = { ...doc };
      delete next.arrivals;
      delete next.stream;
      if (
        input
          .replace(/^\ufeff/, "")
          .trimStart()
          .startsWith(F.arrivalHeader)
      )
        next.arrivals = F.arrivalLog(next, input);
      else next.stream = F.scanLog(next, input);
      mount(next);
      notice(
        "Loaded the addressed readings. Confirm clock and marker ID alignment.",
      );
    } catch (err) {
      notice(err.message, true);
    }
  };
  // This strip summarizes a completed replay. Only arrived readings enter the pose.
  function deliveryPanel(el, r) {
    const n = total() - 2;
    const summary = node("div", null, "deliveryPanel");
    const strip = button("", () => seek(r.first), "deliveryStrip");
    strip.setAttribute("aria-label", "Jump to longest grip-only interval");
    const bins = Math.min(n, 48);
    for (let j = 0; j < bins; j++) {
      let a = 2 + Math.floor((j * n) / bins),
        b = 2 + Math.floor(((j + 1) * n) / bins);
      let gap = false,
        late = false;
      for (let i = a; i < b; i++) {
        const v = r.status[i];
        gap ||= !v.known;
        late ||= !v.delivered;
      }
      strip.append(
        node("span", null, gap ? "unread" : late ? "priorOnly" : "received"),
      );
    }
    summary.append(
      node(
        "strong",
        doc.arrivals.length + " of " + (total() - 3) + " readings delivered",
      ),
      node(
        "p",
        r.lost +
          " missing · " +
          r.delayed +
          " delayed · " +
          r.expired +
          " expired",
      ),
      strip,
      node(
        "p",
        "Teal shows arrivals. Violet uses history. Amber marks a grip-only frame. Long outages and noisy delays can favor interpolation.",
      ),
      button(
        "Longest grip-only interval · " + 10 * r.longest + " ms",
        () => seek(r.first),
        "link",
      ),
    );
    el.append(summary);
  }

  function scanPanel(el) {
    const key = doc.scan;
    el.append(
      node("h3", doc.arrivals ? "Timed sensor log" : "One reading per frame"),
    );
    if (key.sensor_sd_mm)
      el.append(
        node(
          "p",
          "Exploratory fit. Assumed extra sensor noise has a standard deviation of " +
            key.sensor_sd_mm +
            " mm per axis. This value was supplied during calibration.",
        ),
      );
    const on =
      (doc.observation || doc.stream || doc.arrivals) &&
      !F.changed(doc, c).edited;
    if (!doc.observation && !F.changed(doc, c).edited) {
      el.append(
        button(
          doc.stream || doc.arrivals
            ? "Replace sensor log"
            : "Attach sensor log",
          () => $("scanLog").click(),
          "wide",
        ),
      );
      el.append(
        node(
          "p",
          (key.precision
            ? "Accepts a complete schedule or a timed CSV with missing readings. "
            : "Use a complete schedule. ") +
            "Check units, marker IDs and the clock. Replacing the log resets the view.",
        ),
      );
    }
    if (on) {
      const pair = node("div", null, "sitePair");
      for (const [label, id, y] of [
        ["Grips only", "hybrid", result.hybrid],
        ["Cycle", "scan", result.scan],
      ]) {
        const b = button(label, () => commit({ member: id }), "site");
        b.setAttribute("aria-pressed", String(c.member === id));
        if (doc.observation) {
          const err = F.errors(doc.trial, y, doc.observation, key.score_ids);
          b.append(node("strong", fmt(err.mean) + " mm"));
        }
        pair.append(b);
      }
      el.append(pair);
    }
    el.append(
      node(
        "p",
        on && doc.arrivals
          ? doc.demoOutage
            ? "Synthetic interruption. A half-second gap and delayed readings. Only unsampled points count."
            : doc.observation
              ? "Separate arrival log and reference. Instrument independence is unverified."
              : "Timed log loaded. No reference recording is attached."
          : on && doc.stream
            ? doc.observation
              ? "Independent score mask. Readings come from a separate log. Instrument independence is unverified."
              : "One-channel log loaded. No full observation is attached."
            : on
              ? "Mean error at " +
                key.score_ids.length +
                " other points. Each marker reading arrives one frame late. The reference always shows the full pose."
              : doc.observation || doc.stream || doc.arrivals
                ? "Restore the original motion and model to use the measured stream."
                : "Input program only. Use the separate CSV log to estimate the unsensed points.",
      ),
    );
    if (on && doc.arrivals) deliveryPanel(el, result.delivery);
    if (
      on &&
      !doc.source?.separate_sensor &&
      doc.observation &&
      !doc.stream &&
      key.precision &&
      total() >= 170 &&
      (!doc.arrivals || doc.demoOutage)
    ) {
      el.append(
        button(
          doc.demoOutage ? "Restore full sensor log" : "Try a sensor outage",
          () => {
            const tick = frame;
            if (doc.demoOutage) {
              const full = { ...doc };
              delete full.arrivals;
              delete full.demoOutage;
              mount(full);
              seek(tick);
            } else {
              mount(F.outage(doc));
              seek(result.delivery.first);
            }
          },
        ),
      );
    }
    const order = node("div", null, "slots");
    for (const j of key.sites) {
      const b = button("P" + j, () => pick(j), "slot");
      b.setAttribute("aria-label", "Select sampling point " + j);
      order.append(b);
    }
    el.append(order);
    const display = node("p");
    display.id = "slotStatus";
    el.append(display);
    el.append(
      button(
        "Measurement rules",
        () => {
          const p = modal("One scheduled XYZ reading per frame");
          if (key.precision)
            p.append(
              node(
                "p",
                "A timed CSV uses arrival,frame,id,x,y,z. Use zero-based ticks and metres. Omit lost readings and sort by arrival. Multiple readings can arrive together. Keep at least one tick of delay.",
              ),
              node(
                "p",
                "The timed estimate uses only readings received by the current frame. A past estimate never changes. After nine cycles an old reading expires. Without usable samples it falls back to the grips. The violet ring marks the most recently captured point among this frame’s arrivals.",
              ),
            );
          p.append(
            node(
              "p",
              "Two complete poses initialize the model. At 100 Hz the sensor cycles in the order shown, beginning at frame 2. A complete log provides each reading on the next tick. Predictions use the grips and the addressed stream only.",
            ),
            node(
              "p",
              "The highlighted marker and every other sensor address stay out of the error curve, even in the grip-only comparison. Distinct time lags supply an estimate between visits. In Inspect, only the first-hit rule can use the sensor without seeing future readings.",
            ),
            node(
              "p",
              "Existing dense tracks can simulate packet access. Hardware timing, sensor noise and the physical response to a new grip motion require independent measurements. Editing restores the mechanical simulator.",
            ),
          );
        },
        "link",
      ),
    );
    slotButtons = order;
    slotStatus = display;
  }

  let slotButtons = null,
    slotStatus = null;
  const observing = () =>
    c.member === "scan" || (archive() && c.member === "saved_sensor");
  function currentSample() {
    if (!doc.scan || !slotButtons) return null;
    const pos = frame - 3,
      sites = doc.scan.sites;
    if (doc.arrivals && c.member === "scan") {
      const v = result.delivery.status[frame];
      const marker = v?.newest?.[2];
      for (const [i, k] of Array.from(slotButtons.children).entries())
        k.setAttribute("aria-current", String(sites[i] === marker));
      slotStatus.textContent = !v
        ? "Measured starting pose."
        : !v.known
          ? v.newest
            ? "Reading received · grips only on this tick"
            : "No usable history · grips only"
          : v.newest
            ? (v.delivered > 1 ? v.delivered + " arrivals · " : "") +
              "P" +
              marker +
              " · frame " +
              v.newest[1] +
              " · " +
              10 * (frame - v.newest[1]) +
              " ms delay"
            : "No arrival · newest usable reading " +
              10 * (frame - v.latest) +
              " ms old";
      return v?.newest ? v.newest.slice(3) : null;
    }
    const index = c.member === "scan" && pos >= 0 ? pos % sites.length : -1;
    for (const [i, k] of Array.from(slotButtons.children).entries())
      k.setAttribute("aria-current", String(i === index));
    slotStatus.textContent =
      index >= 0
        ? "P" + sites[index] + " · frame " + (frame - 1) + " · 10 ms delay"
        : c.member === "scan"
          ? "Waiting for the first delayed observation."
          : "No additional readings in use.";
    return index < 0
      ? null
      : doc.stream
        ? doc.stream[pos]
        : doc.observation[frame - 1][sites[index]];
  }

  function sensorPanel() {
    const el = $("sitePanel"),
      m = doc.monitor;
    el.hidden = !m && !doc.scan;
    slotButtons = slotStatus = null;
    el.replaceChildren();
    if (doc.scan) return scanPanel(el);
    if (!m) return;
    const h = node("div", null, "spread");
    h.append(
      node("h3", "One extra reading"),
      button("Find P" + m.point, () => pick(m.point), "link"),
    );
    el.append(h);
    const pair = node("div", null, "sitePair");
    const changed = F.changed(doc, c).edited;
    for (const [label, key, mm] of [
      ["Anchors", "saved_open", m.open_mm],
      ["With P" + m.point, "saved_sensor", m.assisted_mm],
    ]) {
      const b = button(label, () => commit({ member: key }), "site");
      b.setAttribute("aria-pressed", String(c.member === key && !changed));
      b.append(node("strong", fmt(mm) + " mm"));
      b.disabled = changed;
      pair.append(b);
    }
    el.append(
      pair,
      node(
        "p",
        changed
          ? "Reset edits to restore the saved estimates."
          : "Mean error on " +
              m.score_ids.length +
              " interior points. Eight calibration motions. P" +
              m.point +
              " contributes XYZ one frame late.",
      ),
    );
    el.append(
      button(
        "How was P" + m.point + " chosen?",
        () => {
          const b = modal("Choosing a sensor");
          b.append(
            node(
              "p",
              "These are estimated errors from withholding calibration motions in pairs. Smaller is better. The extra point is observed one frame late and never counts toward its own score.",
            ),
          );
          for (const x of m.locations) {
            const r = node("div", null, "rankrow");
            r.append(
              node(
                "span",
                "P" +
                  x.point +
                  " · " +
                  x.kind +
                  (x.point === m.point ? " · selected" : ""),
              ),
              node("strong", fmt(x.validation_mm) + " mm"),
            );
            b.append(r);
          }
          b.append(
            node(
              "p",
              "Cross-validation can choose the wrong site. The tips and forks are all excluded from this comparison. Tracks can share estimation errors. Advice assumes stable marker identity and a known layout.",
            ),
          );
        },
        "link",
      ),
    );
  }
  const freezeFrame = () => (frame = Math.min(frame, total() - 1));
  function layerControls() {
    const box = $("layers");
    box.replaceChildren();
    const choices = [
      ["pred", "Prediction"],
      [
        "ref",
        doc.shape_goal ? "Target shape" : isSim() ? "Reference" : "Observation",
      ],
      ["ensemble", "Alternatives"],
      ["nodes", "Landmarks"],
      ["clamps", "Grips"],
      ["trail", "Point path"],
      ["diff", doc.shape_goal ? "Goal distances" : "Error lines"],
      ["grid", "Grid"],
    ];
    for (const [id, title] of choices) {
      if (!doc.observation && !doc.shape_goal && ["ref", "diff"].includes(id))
        continue;
      const display = () => {
        b.setAttribute("aria-pressed", show[id]);
        b.innerHTML =
          '<i class="' + id + '"></i>' + title + svg(show[id] ? "eye" : "off");
      };
      const b = button(
        title,
        () => {
          show[id] = !show[id];
          if (id === "ref" && !show.ref) show.diff = false;
          if (id === "diff" && show.diff) show.ref = true;
          if (!show.pred && !show.ref) show.pred = true;
          layerControls();
          renderFrame();
        },
        "layer",
      );
      display();
      box.append(b);
    }
  }
  function options(id, list, value) {
    $(id).replaceChildren(
      ...list.map(([v, s]) => {
        const o = node("option", s);
        o.value = v;
        return o;
      }),
    );
    $(id).value = String(value);
  }
  // The equilibrium model has different editable parameters and a distinct
  // information budget. The dynamics controls are hidden in this mode.
  function beamScore() {
    const t = job.trial,
      a = t.frame[0];
    const ids = t.driver[1].flatMap((v, i) => (i > a + 1 && !v[0] ? [i] : []));
    return ids.length ? ids : null;
  }
  $("loadedStart").onclick = () => safe(() => mount(F.beamFromTrial(doc)));
  $("hiddenChoice").onchange = (e) =>
    commit({ choice: Number(e.target.value), measurement: null });
  $("useScalar").onclick = () =>
    safe(() => {
      const text = $("scalarValue").value.trim(),
        mm = Number(text);
      check(
        text && Number.isFinite(mm) && Math.abs(mm) <= 100000,
        "Enter the projected position in mm.",
      );
      commit({ choice: -1, measurement: mm, archived: false });
    });
  $("showScalar").onclick = () =>
    safe(() => {
      const h = doc.completion;
      check(
        doc.observation && h && !F.changed(doc, c).simulation,
        "Use only the original reference.",
      );
      const mm = 1000 * F.dot(h.axis, doc.observation[1][h.index]);
      $("scalarValue").value = String(mm);
      commit({ choice: -1, measurement: mm, archived: true });
    });
  $("clearScalar").onclick = () => commit({ measurement: null, choice: -1 });
  function beamPanel() {
    const h = doc.completion;
    const translate = c.member === "translate";
    $("beamRoll").hidden = translate;
    const tr = result.trace.slice(2);
    const peak = Math.max(...tr.map((z) => z[3])),
      step = Math.max(...tr.map((z) => z[2]));
    const wraps = tr
      .slice(1)
      .filter((z, i) => Math.abs(z[4] - tr[i][4]) > Math.PI).length;
    set(
      "beamStatus",
      (translate
        ? "Translation ignores both roll controls. "
        : "Alternatives show the two limits of a common roll change. ") +
        "Peak length change " +
        fmt(peak * 100) +
        "%. Last solver step up to " +
        fmt(step * 1000) +
        " mm." +
        (wraps ? " Angle discontinuities at " + wraps + " steps." : "") +
        (peak > 0.15
          ? " Large extension. Reduce the move or check scale."
          : ""),
    );
    $("beamStatus").className = peak > 0.15 || wraps ? "warning" : "";
    if (!h) return;
    const proj = 1000 * F.dot(h.mean[1], h.axis);
    set(
      "missingExplain",
      "P" +
        h.index +
        " (violet diamond) is inferred in both starting poses. The 12 alternatives match the fitted mean and covariance. They do not bound the true position.",
    );
    $("hiddenChoice").value = String(c.choice);
    const read = job.reading;
    $("scalarUpdate").hidden = !!read;
    $("clearScalar").hidden = c.measurement === null;
    $("showScalar").hidden = !doc.observation || F.changed(doc, c).simulation;
    set(
      "showScalar",
      isSim() ? "Use simulated projection" : "Use recorded projection",
    );
    set(
      "coordinateLabel",
      "P" +
        h.index +
        " at frame 1 · position along (" +
        h.axis.map((v) => v.toFixed(4)).join(", ") +
        ") in mm",
    );
    $("scalarValue").placeholder = proj.toFixed(2);
    set(
      "scalarResult",
      read
        ? "One input, " +
            (read.kind === "simulation"
              ? "simulated"
              : read.kind === "archived"
                ? "archived"
                : "user supplied") +
            " · " +
            fmt(read.mm) +
            " mm. Shift of " +
            fmt(read.standardized) +
            " assumed standard deviations. Verify scale and axes."
        : "Mean prediction " +
            fmt(proj) +
            " mm. A 2 mm sensor SD is assumed. The update starts at the mean. In 74 tests the prior was overconfident and measuring Z worked better.",
    );
    $("scalarResult").className =
      read && Math.abs(read.standardized) > 3 ? "warning" : "";
  }
  function beamModels() {
    const b = modal("Branch orientation");
    b.append(
      node(
        "p",
        "A centerline leaves roll unmeasured. Each alternative turns the side arms around their attachment tangents. The trunk is identical. No collision or material torque is inferred.",
      ),
    );
    const alternatives = [
      ["distributed", "Interpolate between grips"],
      ["local", "Shortest local rotation"],
      ["left", "Carry the near grip orientation"],
      ["right", "Carry the far grip orientation"],
      ["translate", "Keep the original offset"],
    ];
    for (const [v, title] of alternatives) {
      const e = F.experiment(doc, { ...c, member: v });
      let description = "Compute a new forecast";
      if (doc.observation && !F.changed(doc, c).simulation) {
        try {
          const x = F.replay(e).mean;
          const loss = F.errors(e.trial, x, doc.observation, beamScore()).mean;
          description = fmt(loss) + " mm · descriptive mean gap";
        } catch {
          description = "Unresolved geometry";
        }
      }
      choice(b, "compare", title, description, () => {
        $("modal").close();
        commit({ member: v });
      });
    }
    b.append(
      button("Overlay the two roll limits", () => {
        show.ensemble = true;
        layerControls();
        $("modal").close();
        renderFrame();
      }),
    );
  }
  function beamPlan() {
    const result = F.beamActions(doc, c, selected);
    const list = node("section");
    $("advice").replaceChildren(list);
    list.append(
      node("h3", "Worst final miss"),
      node(
        "p",
        "Compare " +
          result.count +
          " grip translations in mm. Excluded " +
          (result.count - result.ranked.length) +
          " for geometry or over 15% terminal strain. Only the end pose is checked, without dynamics, loads or collision checks.",
        "warning",
      ),
    );
    if (!result.ranked.length)
      list.append(
        node(
          "p",
          "No tested end pose met the strain check. Revisit the starting lengths.",
        ),
      );
    for (const m of result.ranked.slice(0, 5)) {
      const box = node("div", null, "rankrow"),
        b = button(
          "Try (" + m.offset.join(", ") + ")",
          () => {
            commit(m.settings);
            panel("action");
            seek(total() - 1);
          },
          "link",
        );
      box.append(b, node("strong", fmt(m.worst) + " mm"));
      list.append(box);
    }
    if (result.ranked.length)
      list.append(
        node(
          "p",
          "The lowest maximum uses the selected material and roll interval. Its nominal miss is " +
            fmt(result.ranked[0].nominal) +
            " mm. Changing the model can reverse the ranking.",
        ),
      );
  }
  function cameraPanel(pane, observed) {
    const el = node("section");
    pane.append(el);
    el.append(node("h3", "One-bit camera test"));
    if (
      !job.trial.chains.slice(1).some((a) => a.slice(1).includes(selected)) ||
      c.member === "translate"
    ) {
      el.append(
        node("p", "Select a side-arm point and a rotating branch model."),
      );
      return;
    }
    el.append(
      node(
        "p",
        "Use nominal timing as the reference. On 74 recorded motions the one-bit policy increased the average miss, and 43 exceeded the assumed bound. This offline test needs the full grip program.",
        "warning",
      ),
    );
    el.append(
      button("Design a measurement", () => {
        const plan = F.rollCamera(job, tracePoints(), selected),
          p = plan.policy,
          q = p.query;
        const when = (k) => (k * dt()).toFixed(2) + " s";
        const render = (i, out) => {
          seek(i);
          if (!observed) {
            out.textContent =
              "Selected " + when(i) + ". No matching reference.";
            return;
          }
          const d = 1000 * norm(sub(doc.observation[i][selected], p.goal));
          out.textContent =
            (isSim() ? "Simulated" : "Recorded") +
            " extra distance at " +
            when(i) +
            " · " +
            fmt(Math.max(0, d - observed.oracle_mm)) +
            " mm.";
        };
        el.replaceChildren(
          node("h3", "One-bit camera test"),
          node(
            "p",
            "Assumed extra roll ±" +
              c.angleRange.toFixed(1) +
              "° and reading error up to " +
              c.readingError.toFixed(1) +
              " mm. Bounds on excess squared miss (mm²) assume one constant extra roll and a correct trunk. The designed bound failed on 43 of 74 recorded motions.",
            "warning",
          ),
          node(
            "p",
            "Nominal " +
              when(p.nominal.index) +
              " · " +
              fmt(p.nominal.bound_mm2) +
              " mm². Without a reading, the guarded choice gives " +
              fmt(p.guard.bound_mm2) +
              " mm².",
          ),
        );
        const feedback = node("p");
        feedback.setAttribute("role", "status");
        el.append(
          button("Guarded · " + when(p.guard.index), () =>
            render(p.guard.index, feedback),
          ),
        );
        const r = p.optimized;
        if (r) {
          const coordinate = 1000 * F.dot(q.axis, q.origin) + r.threshold_mm;
          el.append(
            node(
              "p",
              "At " +
                when(q.frame) +
                " (frame " +
                q.frame +
                "), project P" +
                selected +
                " onto (" +
                q.axis.map((v) => v.toFixed(4)).join(", ") +
                "). Is the coordinate above " +
                coordinate.toFixed(2) +
                " mm?",
            ),
            node(
              "p",
              "With one bit, the model bound is " +
                fmt(r.bound_mm2) +
                " mm². Use the export for full precision.",
            ),
            button("At or below · " + when(r.low.index), () =>
              render(r.low.index, feedback),
            ),
            button("Above · " + when(r.high.index), () =>
              render(r.high.index, feedback),
            ),
          );
          if (observed)
            el.append(
              button(
                isSim() ? "Read the simulated bit" : "Read the recorded bit",
                () => {
                  const high =
                    1000 *
                      F.dot(
                        q.axis,
                        sub(doc.observation[q.frame][selected], q.origin),
                      ) >
                    r.threshold_mm;
                  render((high ? r.high : r.low).index, feedback);
                  feedback.textContent =
                    (high ? "Above. " : "At or below. ") + feedback.textContent;
                },
                "link",
              ),
            );
        } else
          el.append(
            node(
              "p",
              "No reading recommended. A comparison at this precision cannot improve the worst-case bound.",
            ),
          );
        el.append(
          feedback,
          button("Export both decisions", () =>
            download(plan, "json", "camera-roll"),
          ),
        );
      }),
    );
  }

  function modelLabels() {
    if (loaded()) {
      options(
        "member",
        [
          ["distributed", "Roll between grips"],
          ["local", "Local tangent only"],
          ["left", "Orient from near grip"],
          ["right", "Orient from far grip"],
          ["translate", "Translate branches only"],
        ],
        c.member,
      );
      return;
    }
    const list = [["mean", "Weighted mechanics"]];
    if (doc.world.correction) list.unshift(["hybrid", "Calibrated hybrid"]);
    if (doc.world.drift) list.unshift(["hybrid", "Corrected for drift"]);
    doc.world.members.forEach((m, i) =>
      list.push([
        i,
        "Model " +
          (i + 1) +
          " · " +
          Math.round(c.weights[i] * 100) +
          "% weight",
      ]),
    );
    if (
      doc.scan &&
      (doc.observation || doc.stream || doc.arrivals) &&
      !F.changed(doc, c).edited
    )
      list.unshift([
        "scan",
        doc.arrivals ? "Timed sensor log" : "One reading per frame",
      ]);
    if (doc.monitor && !F.changed(doc, c).edited)
      list.unshift(
        ["saved_open", "Saved · anchors only"],
        ["saved_sensor", "Saved · one sensor"],
      );
    options("member", list, c.member);
  }
  function mount(d) {
    const incoming =
      d.format === "realityforge.capture/1" ? F.fromCapture(d) : F.validate(d);
    const newResult = F.replay(incoming);
    attachReadings(incoming, newResult);
    stop();
    cancelAnimationFrame(queue);
    queue = 0;
    doc = incoming;
    result = newResult;
    job = doc;
    c = F.defaults(doc);
    history = [];
    activePlan = null;
    const t = doc.trial;
    show = {
      pred: true,
      ref: !!(doc.observation || doc.shape_goal),
      nodes: true,
      ensemble: loaded(),
      clamps: true,
      grid: true,
      diff: false,
      trail: false,
    };
    selected =
      t.chains.length > 1
        ? t.chains[1].at(-1)
        : t.chains[0][Math.floor(t.chains[0].length / 2)];
    if (t.driver[1][selected][0])
      selected = t.driver[1].findIndex((a) => !a[0]);
    selected = doc.scan
      ? F.scanMarker(doc)
      : doc.monitor
        ? studyCenter()
        : Math.max(0, selected);
    if (loaded() && t.chains.length > 1) selected = F.referenceMarker(t);
    frame = pos = Math.floor(total() * 0.42);
    $("scrub").max = total() - 1;
    set("name", doc.label || "Imported cable");
    set(
      "origin",
      doc.source?.kind === "depth"
        ? isSim()
          ? "Synthetic pose"
          : "Depth fit"
        : isSim()
          ? "Simulation"
          : doc.source?.kind === "recorded"
            ? "Motion capture"
            : doc.source?.kind === "markerless"
              ? "Tracked"
              : doc.observation
                ? "Imported"
                : "Prediction",
    );
    $("origin").classList.toggle("live", doc.source?.kind === "recorded");
    set(
      "subtitle",
      t.start[0].length +
        " landmarks  ·  " +
        (t.chains.length - 1) +
        " side branches  ·  " +
        (1 / dt()).toFixed(1).replace(/\.0$/, "") +
        " Hz",
    );
    set("duration", ((total() - 1) * dt()).toFixed(2));
    options(
      "point",
      t.start[0].map((_, i) => [i, "P" + i]),
      selected,
    );
    options(
      "grip",
      F.grips(t).map((g, j) => [
        j,
        "Grip " +
          String.fromCharCode(65 + j) +
          " · " +
          g.map((i) => "P" + i).join(" & "),
      ]),
      0,
    );
    options(
      "span",
      edges(t.chains)
        .map(([i, j], k) => [k, "Span P" + i + " – P" + j])
        .filter(
          ([k]) => !loaded() || (k >= t.frame[0] && k < t.chains[0].length - 2),
        ),
      c.span,
    );
    $("loadedStart").hidden =
      loaded() ||
      !F.canLoad(t) ||
      !!doc.scan ||
      !!doc.monitor ||
      !!doc.shape_goal;
    $("matterSection").hidden = loaded();
    $("environmentSection").hidden = loaded();
    $("beamParameters").hidden = !loaded();
    $("releaseLabel").hidden = loaded();
    $("release").disabled = loaded();
    $("pin").hidden = loaded();
    $("posePanel").hidden = !loaded() || !doc.completion;
    $("scalarValue").value = "";
    if (loaded() && doc.completion) {
      options(
        "hiddenChoice",
        [
          [-1, "Conditional mean"],
          ...doc.completion.points.map((_, k) => [k, "Hypothesis " + (k + 1)]),
        ],
        -1,
      );
    }
    set(
      "planWarning",
      loaded()
        ? "Static end positions from reset. No timing, collision, actuator or load guarantee."
        : "Simulated from reset. Each move takes 1.6 s or less. Confirm actual reach, clearance and load separately.",
    );
    const count = doc.source?.calibration_count;
    const evidence = $("provenance");
    evidence.replaceChildren();
    for (const [category, content] of [
      [
        "Input",
        doc.source?.kind === "depth"
          ? doc.source.label
          : isSim()
            ? "Generated motion"
            : doc.source?.label || "Local file",
      ],
      [
        "Calibration",
        loaded()
          ? doc.completion
            ? count
              ? count + " motions for the start"
              : "Paired starting prior"
            : "No response fit"
          : doc.source?.kind === "depth"
            ? "No motion data"
            : doc.monitor
              ? "8 for stored estimates"
              : count
                ? count + " experiments"
                : isSim()
                  ? "Scenario presets"
                  : "Two-frame estimate",
      ],
      [
        "Inferred",
        loaded()
          ? doc.completion
            ? "Marker P" + doc.completion.index + " and branch frames"
            : "Span lengths and branch frames"
          : doc.source?.kind === "depth"
            ? "Axis, scale from camera and mask"
            : isSim()
              ? "Model alternatives"
              : "Lengths and rest shape",
      ],
      [
        "Assumed",
        loaded()
          ? "Loaded pose, rigid arms, no inertia"
          : doc.source?.kind === "depth"
            ? "Virtual grips and zero velocity"
            : "Gravity, radius and grip behavior",
      ],
    ]) {
      const row = node("p");
      row.append(node("strong", category + " "), String(content));
      evidence.append(row);
    }
    $("relaxed").checked = false;
    bracket = null;
    if (doc.shape_goal) {
      $("reachCap").value = String(
        1000 * Number(doc.shape_search?.virtual_radius_m ?? 0.1),
      );
    }
    view.fit(t, tracePoints(), doc.shape_goal);
    angle = "3d";
    trace = [];
    shot = null;
    panel("model");
    layerControls();
    buildSliders();
    refresh();
    $("side").classList.remove("open");
  }
  function stop() {
    cancelAnimationFrame(motionRequest);
    motionRequest = 0;
    playing = false;
    last = 0;
    $("play").innerHTML = svg("play");
    $("play").setAttribute("aria-label", "Play");
  }
  function play() {
    if (!doc) return;
    if (playing) {
      stop();
      return;
    }
    if (frame >= total() - 1) pos = frame = 0;
    playing = true;
    last = 0;
    $("play").innerHTML = svg("pause");
    $("play").setAttribute("aria-label", "Pause");
    motionRequest = requestAnimationFrame(animate);
  }
  function animate(t) {
    if (!playing) return;
    if (last)
      pos +=
        (Math.min(0.12, (t - last) / 1000) * Number($("speed").value)) / dt();
    last = t;
    if (pos >= total()) {
      if ($("repeat").getAttribute("aria-pressed") === "true") pos %= total();
      else {
        pos = total() - 1;
        stop();
      }
    }
    const i = Math.floor(pos);
    if (i !== frame) {
      frame = i;
      renderFrame();
    }
    if (playing) motionRequest = requestAnimationFrame(animate);
  }
  function seek(f) {
    if (!doc) return;
    stop();
    pos = frame = clip(Math.round(f), 0, total() - 1);
    renderFrame();
  }
  function pick(i) {
    selected = i;
    $("point").value = i;
    activePlan = null;
    const match = edges(doc.trial.chains).findIndex(
      ([a, b]) => b === i || (i === 0 && a === 0),
    );
    if (
      match >= 0 &&
      c.section === 1 &&
      (!loaded() ||
        (match >= doc.trial.frame[0] && match < doc.trial.chains[0].length - 2))
    ) {
      c.span = match;
      $("span").value = match;
    }
    planLabel();
    renderFrame();
  }
  function panel(id) {
    tab = id;
    for (const b of $all("[data-tab]")) {
      $(b.dataset.tab).hidden = id !== b.dataset.tab;
      b.setAttribute("aria-pressed", String(id === b.dataset.tab));
    }
    document.querySelector(".scroll").scrollTop = 0;
    set(
      "editHint",
      tab === "action"
        ? "Drag a grip to apply an offset"
        : "Drag to orbit · Scroll to zoom · Select a marker",
    );
    if (doc && job) {
      planLabel();
      renderFrame();
    }
  }
  function planLabel() {
    set(
      "planningPoint",
      "Move P" +
        selected +
        " toward a target directly above or below its initial position. Compare grip " +
        String.fromCharCode(65 + c.grip) +
        (loaded()
          ? " moves under a bounded roll assumption."
          : " moves in every model.") +
        (doc.monitor
          ? " Planning uses the editable mechanics. The two saved estimates cover only the original motion."
          : ""),
    );
    if (!activePlan) $("advice").replaceChildren();
    if (tab === "inspect") inspect();
  }
  function queueRefresh() {
    if (queue) return;
    queue = requestAnimationFrame(() => {
      queue = 0;
      simulate();
    });
  }
  function saveUndo() {
    if (history.length > 48) history.shift();
    history.push(structuredClone(c));
  }
  function commit(patch, record = true, immediate = true) {
    stop();
    if (record) saveUndo();
    Object.assign(c, patch);
    activePlan = null;
    if (
      F.changed(doc, c).edited &&
      (c.member === "hybrid" ||
        c.member === "scan" ||
        String(c.member).startsWith("saved_"))
    ) {
      c.member = "mean";
      if (doc.monitor)
        notice("Editing now uses the three pose-derived mechanical models.");
    }
    if (immediate) simulate();
    else queueRefresh();
  }
  function simulate() {
    if (queue) {
      cancelAnimationFrame(queue);
      queue = 0;
    }
    try {
      const all = F.experiment(doc, c, false);
      if (!F.changed(doc, c).edited && doc.world?.correction)
        all.world.correction = doc.world.correction;
      if (!F.changed(doc, c).edited && doc.world?.drift)
        all.world.drift = doc.world.drift;
      F.validate(all);
      const group = F.replay(all);
      if (!F.changed(doc, c).edited) attachReadings(doc, group);
      job = all;
      result = group;
      if (Number.isInteger(c.member)) result.mean = result.runs[c.member].xyz;
      refresh();
    } catch (e) {
      notice(e.message, true);
      if (history.length) {
        c = history.pop();
        refresh();
      }
    }
  }
  const sliders = [];
  function slider(box, key, text, min, max, step, format) {
    const group = node("div", null, "param"),
      head = node("div", null, "spread");
    const label = node("label", text),
      out = node("output"),
      input = node("input");
    label.htmlFor = "s-" + key;
    out.setAttribute("for", "s-" + key);
    input.id = "s-" + key;
    input.type = "range";
    input.min = min;
    input.max = max;
    input.step = step;
    const update = () => {
      input.value = c[key];
      out.textContent = format(c[key]);
      input.setAttribute("aria-valuetext", out.textContent);
    };
    let moving = false;
    input.oninput = () => {
      if (!moving) {
        saveUndo();
        moving = true;
      }
      c[key] = Number(input.value);
      if (["start", "duration"].includes(key)) {
        if (c.start + c.duration > 1)
          c[key === "start" ? "duration" : "start"] = +(1 - c[key]).toFixed(3);
      }
      update();
      if (key === "goal") {
        activePlan = null;
        $("undo").disabled = false;
        planLabel();
        renderFrame();
        return;
      }
      commit({}, false, false);
    };
    input.onchange = () => {
      moving = false;
    };
    head.append(label, out);
    group.append(head, input);
    $(box).append(group);
    sliders.push(update);
  }
  function buildSliders() {
    sliders.length = 0;
    for (const box of [
      "material",
      "beamStiffness",
      "beamRoll",
      "geometry",
      "segment",
      "environment",
      "table",
      "sphere",
      "surface",
      "motion",
      "timing",
      "goal",
    ])
      $(box).replaceChildren();
    const factor = (x) => x.toFixed(2) + "×",
      mm = (x) => Math.round(x) + " mm",
      pct = (x) => Math.round(100 * x) + "%";
    if (loaded()) {
      const degrees = (x) => Number(x).toFixed(1) + "°";
      slider(
        "beamStiffness",
        "stretch",
        "Stretch penalty",
        0,
        Math.max(500, c.stretch),
        0.5,
        (v) => v.toFixed(1),
      );
      slider(
        "beamStiffness",
        "socket",
        "Socket penalty",
        0,
        Math.max(100, c.socket),
        0.5,
        (v) => v.toFixed(1),
      );
      slider("beamStiffness", "iterations", "Iterations", 0, 120, 1, (v) =>
        String(v),
      );
      slider("beamRoll", "rollLeft", "Near grip", -180, 180, 0.5, degrees);
      slider("beamRoll", "rollRight", "Far grip", -180, 180, 0.5, degrees);
      slider("beamRoll", "angleRange", "Uncertainty ±", 0.5, 80, 0.5, degrees);
      slider(
        "beamRoll",
        "readingError",
        "Reading bound",
        0,
        100,
        0.5,
        (v) => v.toFixed(1) + " mm",
      );
    } else {
      slider("material", "bend", "Bend resistance", 0.05, 4, 0.05, factor);
      slider("material", "drag", "Damping", 0, 4, 0.05, factor);
    }
    slider(
      "geometry",
      "length",
      loaded() ? "Moving span lengths" : "Total rest length",
      0.8,
      1.2,
      0.005,
      pct,
    );
    slider("segment", "section", "Local rest length", 0.55, 1.5, 0.01, pct);
    if (!loaded())
      slider(
        "environment",
        "gravity",
        "Gravity",
        0,
        24,
        0.01,
        (x) => x.toFixed(2) + " m/s²",
      );
    const p = doc.trial.start[1],
      r = view.span;
    const lo = (i) => Math.min(...p.map((v) => v[i])) - r,
      hi = (i) => Math.max(...p.map((v) => v[i])) + r;
    const meter = (x) => mm(x * 1000);
    if (!loaded())
      slider("table", "floor", "Plane height", lo(2), hi(2), 0.001, meter);
    if (!loaded())
      slider("surface", "friction", "Friction", 0, 1.5, 0.01, (x) =>
        x.toFixed(2),
      );
    if (!loaded())
      slider("sphere", "radius", "Sphere radius", 0.005, 0.25, 0.001, meter);
    for (const [i, a] of ["X", "Y", "Z"].entries()) {
      if (!loaded())
        slider("sphere", "ball" + a, "Center " + a, lo(i), hi(i), 0.001, meter);
      slider("motion", a.toLowerCase(), a + " offset", -180, 180, 1, mm);
    }
    const seconds = (x) => (x * dt() * (total() - 2)).toFixed(2) + " s";
    slider("timing", "start", "Start", 0, 0.95, 0.01, seconds);
    slider("timing", "duration", "Duration", 0.05, 1, 0.01, seconds);
    slider("goal", "goal", "Target Z offset", -150, 150, 1, mm);
  }
  let searching = 0,
    bracket = null;
  function relaxedPose() {
    if (tab !== "plan" || !doc?.shape_goal || !bracket || !$("relaxed").checked)
      return null;
    const p = doc.trial.start[1];
    return [
      ...p.slice(0, 2),
      ...bracket.witness_m,
      ...p.slice(-2).map((x) => add(x, bracket.upper_shift_m)),
    ];
  }
  $("proof").onclick = () =>
    safe(() => {
      if (doc?.shape_goal && bracket)
        download(bracket, "json", "geometry-check");
    });
  $("relaxed").onchange = () => renderFrame();
  function reachSummary() {
    const b = $("reachCurrent");
    $("reach").hidden = !doc.shape_goal;
    searching++;
    $("reachCompare").disabled = false;
    $("reachList").replaceChildren();
    b.replaceChildren();
    $("reachLimits").replaceChildren();
    if (!doc.shape_goal) return;
    const input = $("reachCap");
    const r = Number(input.value) / 1000;
    if (input.value === "" || !Number.isFinite(r) || r < 0 || r > 0.5) {
      set("reachBound", "Choose a displacement between 0 and 500 mm.");
      $("reachCompare").disabled = true;
      bracket = null;
      $("proof").disabled = $("relaxed").disabled = true;
      return;
    }
    const q = F.shapeLimits(doc, r);
    if (!bracket || bracket.radius_m !== r)
      bracket = F.shapeCertificate(doc, r);
    $("proof").disabled = $("relaxed").disabled = false;
    $("reachLimits").append(
      node("strong", "Best static fit"),
      node(
        "div",
        (bracket.minimum_error_um / 1000).toFixed(3) +
          " – " +
          (bracket.witness_error_um / 1000).toFixed(3) +
          " mm",
        "boundRange",
      ),
      node(
        "p",
        "Bounds on the mean interior gap for the inferred points. Each span may shorten freely or extend up to 5% from its initial length. This ignores loads, collisions and how to get there. The digits describe a numerical check, not camera accuracy.",
      ),
    );
    const stats = F.shapeStats(doc, result.runs);
    const worst = Math.max(...stats.map((s) => s.error));
    const peak = 100 * Math.max(...stats.map((s) => s.peak));
    const row = (key, value) => {
      const line = node("div", null, "rankrow");
      line.append(node("span", key), node("strong", value));
      b.append(line);
    };
    const builtIn = doc.shape_search?.checks;
    const note =
      q.tipMiss >= 0.100001
        ? "Exact match unreachable with these grips. At least one grip misses by " +
          (Math.floor((q.tipMiss - 1e-6) * 10) / 10).toFixed(1) +
          " mm or more."
        : "The grip displacement bound alone does not resolve reachability.";
    set("reachBound", note);
    row("Goal length difference", fmt(q.difference * 1000) + " mm");
    row("Current worst model", fmt(worst) + " mm");
    row("Peak stretch from start", fmt(peak) + "%");
    let pinProblem = false;
    for (const p of job.trial.driver)
      for (let j = 0; j < p.length; j++) {
        const moved = norm(sub(p[j].slice(1), doc.trial.start[1][j]));
        if (
          (j < 2 && moved > 1e-7) ||
          (j >= p.length - 2 && moved > r + 1e-7) ||
          ((j < 2 || j >= p.length - 2) && !p[j][0])
        )
          pinProblem = true;
      }
    if (pinProblem)
      b.append(
        node(
          "p",
          "The loaded motion releases or moves grips outside the assumptions above. Compare paths to apply this limit.",
          "warning",
        ),
      );
    if (doc.source.orientation === "background plane assumed horizontal")
      row(
        "Minimum plane clearance",
        fmt(Math.min(...stats.map((s) => s.clear))) + " mm",
      );
    if (peak > 5.00001)
      b.append(
        node(
          "p",
          "The 5% extension assumption fails in at least one current model.",
          "warning",
        ),
      );
    if (builtIn && builtIn.start_clearance_mm < 0)
      b.append(
        node(
          "p",
          "The initial fitted tube extends " +
            fmt(-builtIn.start_clearance_mm) +
            " mm below the orientation plane. It is not a measured contact.",
          "warning",
        ),
      );
    b.append(
      node(
        "p",
        "Loss averages the last ten frames at the original interior points. The cap constrains new searches only.",
      ),
    );
  }
  async function compareShapes() {
    stop();
    const ticket = ++searching;
    const output = $("reachList");
    const btn = $("reachCompare");
    btn.disabled = true;
    output.replaceChildren(node("p", "Checking candidate paths…"));
    const same = () => ticket === searching;
    let lastYield = 0;
    try {
      const calc = await F.searchShape(
        doc,
        c,
        Number($("reachCap").value) / 1000,
        async (count) => {
          if (!same()) throw Error("Search cancelled.");
          if (performance.now() - lastYield > 75) {
            output.replaceChildren(
              node("p", count + " simulated paths evaluated"),
            );
            await new Promise((resolve) => requestAnimationFrame(resolve));
            lastYield = performance.now();
          }
        },
      );
      if (!same()) return;
      output.replaceChildren(
        node(
          "p",
          calc.size +
            " paths. Choose a row to replay its worst-case comparison across the models. This replaces any action offsets.",
        ),
      );
      for (const [label, x] of [
        ["Hold", calc.hold],
        ["Direct", calc.direct],
        ["Best tested", calc.best],
      ]) {
        output.append(
          button(
            label + " · " + fmt(x.worst) + " mm",
            () => {
              if (!same()) return;
              commit({
                ...F.actionDefaults(),
                program: "shape",
                grip: 1,
                shapeMove: { middle: x.middle, end: x.end },
                member: "mean",
              });
              seek(total() - 1);
              view.fit(job.trial, tracePoints(), doc.shape_goal);
              renderFrame();
              notice("Path loaded. Use Undo to restore the previous action.");
            },
            "wide",
          ),
        );
      }
    } catch (e) {
      if (same()) output.replaceChildren(node("p", e.message, "warning"));
    } finally {
      if (same()) btn.disabled = false;
    }
  }
  $("reachCompare").onclick = () => safe(compareShapes);
  $("reachCap").oninput = () => {
    if (doc?.shape_goal) {
      reachSummary();
      renderFrame();
    }
  };
  function refresh() {
    freezeFrame();
    modelLabels();
    for (const k of ["ground", "obstacle", "self", "release"])
      $(k).checked = c[k];
    const programOptions = [
      ["record", doc.shape_goal ? "Loaded path" : "Original motion"],
      ["reset", "Hold starting pose"],
    ];
    if (c.shapeMove) programOptions.push(["shape", "Compared path"]);
    options("program", programOptions, c.program);
    for (const k of ["span", "grip", "profile"]) $(k).value = c[k];
    sliders.forEach((fn) => fn());
    const comparing = doc.world?.family === "support";
    $("fixtureControls").hidden = !comparing;
    $("forceSupport").checked = !!c.forceSupport;
    $("surfaceControls").hidden = comparing && !c.forceSupport;
    $("table").hidden = !c.ground;
    $("sphere").hidden = !c.obstacle;
    $("surface").hidden =
      !(comparing && !c.forceSupport) && !c.obstacle && !c.ground;
    $("undo").disabled = !history.length;
    $("grip").disabled = F.grips(doc.trial).length === 0;
    const kind = Number.isInteger(c.member)
      ? doc.world.members[c.member]
      : null;
    const about = loaded()
      ? "Each step starts from the loaded pose. The short tail follows the grip. Forces, inertia and obstacle contact are unknown."
      : c.member === "scan"
        ? "Mechanical prediction plus a correction learned from eight motions. Editing stops the sensor replay."
        : archive()
          ? "Stored estimate. Edits switch to three separate mechanical models fitted to the starting poses."
          : kind
            ? describe(kind)
            : optimal()
              ? doc.world.drift
                ? "Subtract drift under a held drive. Edits switch to mechanics. Inside neighbors remain scored."
                : "Mechanics plus a learned correction. Editing switches to the mechanical models."
              : doc.world.members.length +
                " weighted models. Adjust the constraints to compare their responses.";
    const hint =
      comparing && !c.forceSupport
        ? " Supports are hypotheses. Select one to inspect contacts."
        : "";
    const issue =
      comparing && doc.world.members[0].support_fit_mm > 15
        ? " All fits exceed 15 mm. Check the layout or capture."
        : "";
    set("explanation", about + hint + issue);
    sensorPanel();
    if (loaded()) beamPanel();
    reachSummary();
    if (doc.source?.kind === "depth") {
      set(
        "explanation",
        about +
          " Single-pose inference. No observed dynamics." +
          (doc.shape_goal ? " In Plan, compare paths and check reach." : ""),
      );
    }
    const hybridOption = $("member").querySelector('option[value="hybrid"]');
    if (hybridOption) hybridOption.disabled = F.changed(doc, c).edited;
    planLabel();
    const y = tracePoints(),
      change = F.changed(doc, c);
    const comparable =
      doc.observation &&
      !change.simulation &&
      doc.trial.driver.every((row) =>
        row.every((x, i) => x[0] === doc.trial.driver[0][i][0]),
      );
    const isKnown = doc.source?.kind === "recorded";
    if (doc.shape_goal) {
      trace = F.shapeTrace(doc, y);
      set("metricName", "To goal");
      set("mean", fmt(average(trace.slice(-10))) + " mm end");
      foot =
        "Simulation only. Amber is a static target. Distances use the original interior points.";
    } else if (comparable) {
      trace = F.errors(
        job.trial,
        y,
        doc.observation,
        loaded()
          ? beamScore()
          : (doc.scan?.score_ids ?? doc.monitor?.score_ids),
      ).trace;
      set("metricName", isSim() ? "Frame gap" : "Frame error");
      set("mean", fmt(average(trace.slice(2))) + " mm mean");
      foot = loaded()
        ? (isSim() ? "Synthetic. " : "") +
          (change.edited || doc.source?.edited ? "Edited assumptions. " : "") +
          "Mean gap beyond the first free span. The short tail and both starting poses are excluded."
        : doc.scan
          ? (isSim() ? "Synthetic. " : "") +
            (c.member === "scan"
              ? doc.arrivals
                ? "Arrival times applied. "
                : "10 ms delayed stream. "
              : "") +
            "Only points outside the grip and sensor sets count."
          : doc.monitor
            ? (isSim() ? "Synthetic. " : "Tracked data. ") +
              "Only interior points count. Forks, tips, grips and starting poses are excluded."
            : isSim()
              ? "Simulated reference. The gap uses free landmarks only."
              : isKnown && !change.edited
                ? "Mean 3D distance at free landmarks. The two starting frames are excluded."
                : "Free landmarks only. The comparison is descriptive after editing or fitting.";
    } else {
      trace = y.map((p, k) =>
        average(p.map((v, i) => 1000 * norm(sub(v, y[0][i])))),
      );
      set("metricName", "Displacement");
      set("mean", fmt(Math.max(...trace)) + " mm peak");
      foot = doc.observation
        ? "Simulated intervention. The original path is context only. No recorded error is available."
        : c.member === "scan"
          ? "One-point stream only. No independent error score is available."
          : "Forecast only. No matching observations are attached.";
    }
    set("comparison", foot);
    $("comparison").classList.toggle("warn", !comparable);
    set(
      "editHint",
      tab === "action"
        ? "Drag a grip to apply an offset"
        : "Drag to orbit · Scroll to zoom · Select a marker",
    );
    renderFrame();
  }
  function renderFrame() {
    if (!result) return;
    const t = job.trial,
      n = t.start[0].length;
    const selectedRun = Number.isInteger(c.member) ? c.member : null;
    const run = result.runs[selectedRun ?? 0],
      settings = loaded()
        ? null
        : job.world.members[selectedRun ?? 0].model.settings;
    const xyz = tracePoints();
    const prediction = xyz[frame],
      obs = doc.observation?.[frame] ?? doc.shape_goal;
    const driven = t.driver[frame].flatMap((q, i) => (q[0] ? [i] : []));
    const physical = selectedRun !== null;
    const omit =
      job.world?.family === "support" &&
      !physical &&
      job.world.members.length > 1;
    const pairs = edges(t.chains);
    const links = physical
      ? job.world.members[selectedRun].model.links
          .filter((r) => r[4] !== 2)
          .map((a) => a.slice(0, 2))
      : pairs;
    const flags = physical
      ? run.flags.slice(frame * run.n, (frame + 1) * run.n)
      : null;
    const target =
      tab === "plan"
        ? add(t.start[1][selected], [0, 0, c.goal / 1000])
        : tab === "inspect"
          ? shot?.goal
          : null;
    const trail = show.trail
      ? xyz.slice(0, frame + 1).map((p) => p[selected])
      : null;
    view.scene = {
      pose: physical ? run.full[frame] : prediction,
      ref: obs,
      sample: currentSample(),
      relaxed: relaxedPose(),
      inferredTube: doc.source?.kind === "depth",
      links,
      edges: pairs,
      driven,
      selected,
      floor: loaded() || omit ? -1000 : settings[4],
      ball: loaded() || omit ? [0, 0, 0, 0] : settings.slice(7, 11),
      radius: loaded() ? 0.004 : settings[6],
      bits: flags,
      count: n,
      show,
      trail,
      edit: tab === "action",
      ensemble: result.runs.map((x) => x.xyz[frame]),
      inferredPoint: loaded() ? doc.completion?.index : null,
      arcs:
        loaded() && frame >= 2 && result.runs.length > 1 && show.ensemble
          ? F.rollArcs(t, prediction, c.angleRange)
          : null,
      target,
    };
    view.draw();
    const change = F.changed(doc, c);
    const warning =
      c.member === "scan" && doc.arrivals && frame >= 2
        ? !result.delivery.status[frame].known
          ? "Grips only · no usable reading"
          : result.delivery.status[frame].newest
            ? "Violet · arriving reading"
            : "Using sensor history"
        : c.member === "scan" && frame >= 3
          ? "Violet · previous reading"
          : doc.shape_goal
            ? relaxedPose()
              ? "Violet · static fit   /   Amber · goal"
              : "Amber · target shape"
            : change.simulation
              ? "Simulation · New conditions"
              : loaded() && show.ensemble && result.runs.length > 1
                ? "Roll limits · ±" + c.angleRange.toFixed(1) + "°"
                : omit
                  ? "Multiple support hypotheses"
                  : flags?.some((x) => x & 14)
                    ? "Model contact"
                    : "";
    set("callout", warning);
    set(
      "point-kind",
      (driven.includes(selected)
        ? "Driven"
        : doc.scan?.sites.includes(selected)
          ? "Sensor site · unscored"
          : archive() &&
              c.member === "saved_sensor" &&
              selected === doc.monitor.point
            ? "Sensor · 1 frame late"
            : doc.monitor && !doc.monitor.score_ids.includes(selected)
              ? "Unscored marker"
              : !t.observed[1][selected]
                ? "Generated"
                : "Free marker") + " · mm",
    );
    const coordinates = $("coordinates");
    const row = (values) => {
      const el = node("div", null, "coord");
      for (const v of values) el.append(node("span", v));
      return el;
    };
    coordinates.replaceChildren(
      row(["", "Pred.", doc.shape_goal ? "Goal" : "Ref."]),
      ...[0, 1, 2].map((i) =>
        row([
          "XYZ"[i],
          at(prediction[selected][i]),
          obs ? at(obs[selected][i]) : "—",
        ]),
      ),
    );
    const pin = c.pins.includes(selected);
    $("pin").innerHTML = svg("pin") + (pin ? "Free landmark" : "Fix in place");
    $("pin").disabled = loaded() || !!doc.trial.driver[1][selected][0];
    set("time", (frame * t.dt).toFixed(2));
    $("scrub").value = frame;
    $("scrub").setAttribute(
      "aria-valuetext",
      "Frame " + frame + ", " + (frame * t.dt).toFixed(2) + " seconds",
    );
    set("stat", fmt(trace[frame] || 0));
    plot();
  }
  function plot() {
    const cv = $("trace"),
      ctx = cv.getContext("2d"),
      w = cv.clientWidth,
      h = cv.clientHeight;
    if (!w || !h || !trace.length) return;
    const r = Math.min(2, devicePixelRatio || 1);
    if (cv.width !== Math.round(w * r) || cv.height !== Math.round(h * r)) {
      cv.width = Math.round(w * r);
      cv.height = Math.round(h * r);
    }
    ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const high = Math.max(1, ...trace),
      tick = 10 ** Math.floor(Math.log10(high / 2));
    const maximum = Math.ceil(high / tick) * tick;
    const right = 33,
      x = (i) => 5 + (i * (w - right - 10)) / (trace.length - 1),
      y = (v) => h - 20 - (v * (h - 27)) / maximum;
    ctx.font = '11px "IBM Plex Mono",monospace';
    ctx.fillStyle = "#58696d";
    function segment(x0, y0, x1, y1, col, width) {
      ctx.strokeStyle = col;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }
    ctx.textAlign = "right";
    for (let j = 0; j <= 2; j++) {
      const v = (maximum * j) / 2;
      segment(x(0), y(v), x(trace.length - 1), y(v), "#dbe4e6", 0.9);
      ctx.fillText(String(+v.toFixed(1)), w - 1, y(v) + 4);
    }
    const ticks = w < 315 ? 2 : 4;
    for (let i = 0; i <= ticks; i++) {
      const f = ((trace.length - 1) * i) / ticks;
      ctx.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
      ctx.fillText((dt() * f).toFixed(1) + "s", x(f), h - 2);
    }
    ctx.beginPath();
    trace.forEach((v, i) =>
      i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v)),
    );
    ctx.strokeStyle = "#126c7c";
    ctx.lineWidth = 1.7;
    ctx.stroke();
    if (tab === "inspect" && shot)
      segment(x(shot.index), 1, x(shot.index), h - 15, "#2f70bb", 2.2);
    segment(x(frame), 1, x(frame), h - 15, "#31494e", 1.2);
    ctx.fillStyle = "#126c7c";
    ctx.beginPath();
    ctx.arc(x(frame), y(trace[frame]), 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1.3;
    ctx.stroke();
  }
  function describe(m) {
    const q = m.law || {};
    if (!Number.isFinite(q.bend) && m.model) {
      const { settings, bends } = m.model;
      const features = [
        settings[4] > -999 ? "Plane" : "",
        settings[7] > 0 ? "Sphere" : "",
        m.tangent ? "Fixed tangent" : "",
      ].filter(Boolean);
      if (bends.length) {
        const rates = bends.map((b) => b[4]);
        const low = Math.min(...rates),
          high = Math.max(...rates);
        features.push(
          "Bend " + fmt(low) + (high > low ? "–" + fmt(high) : "") + " s⁻²",
        );
      }
      features.push("Damping " + fmt(settings[2]) + " s⁻¹");
      return features.join(" · ");
    }
    if (typeof m.tangent === "boolean")
      return (
        (m.tangent ? "Fixed tangent" : "Free tangent") +
        " · bend rate " +
        fmt(q.bend) +
        " s⁻²"
      );
    if (m.surface && m.surface !== "user") {
      const what =
        {
          plane: "Flat support",
          ball: "Sphere",
          none: "Unsupported",
          both: "Plane and sphere",
        }[m.surface] || "Unknown support";
      return (
        what +
        " · bend rate " +
        Number(q.bend).toFixed(0) +
        " s⁻² · damping " +
        Number(q.drag).toFixed(1) +
        " s⁻¹"
      );
    }
    const material =
      {
        cord: "Tension only",
        inverse: "Inferred preload",
        set: "Initial curvature",
        history: "Median curvature",
        straight: "Straight rest",
      }[q.material] || "Custom";
    const g =
      {
        refined: "subdivided",
        median: "median",
        arc: "expanded",
        pose: "initial",
      }[q.geometry] || "custom";
    return (
      material + " · " + g + " shape · " + (q.contact || "custom") + " grips"
    );
  }
  function modal(title) {
    stop();
    set("dialogTitle", title);
    $("dialogBody").replaceChildren();
    if (!$("modal").open) $("modal").showModal();
    return $("dialogBody");
  }
  function choice(box, ico, title, details, action) {
    const b = button(
      null,
      () => {
        $("modal").close();
        action();
      },
      "choice wide",
    );
    b.innerHTML = svg(ico);
    const tx = node("div", title);
    tx.append(node("span", details));
    b.append(tx);
    box.append(b);
  }
  function download(content, ext, name = "cable") {
    const data =
      typeof content === "string" ? content : JSON.stringify(content);
    const url = URL.createObjectURL(
      new Blob([data], {
        type: ext === "json" ? "application/json" : "text/plain",
      }),
    );
    const a = node("a");
    a.href = url;
    a.download = name + "." + ext;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
  function showModels() {
    if (loaded()) return beamModels();
    const box = modal("Competing explanations");
    box.append(
      node(
        "p",
        "Weights compare fit within this set. A close fit does not uniquely identify stiffness, friction or a hidden branch.",
      ),
    );
    doc.world.members.forEach((m, i) => {
      const r = node("div", null, "optionrow"),
        l = node("div"),
        h = m.model.latent?.[0].length || 0;
      l.append(
        node(
          "strong",
          "Model " + (i + 1) + " · " + (100 * c.weights[i]).toFixed(1) + "%",
        ),
        node("p", describe(m)),
        node(
          "p",
          (h ? h + " generated points · " : "") +
            (Number.isFinite(m.support_fit_mm)
              ? "Calibration fit " + fmt(m.support_fit_mm) + " mm"
              : Number.isFinite(m.validation_mm)
                ? "Selection error " + fmt(m.validation_mm) + " mm"
                : typeof m.tangent === "boolean"
                  ? "Endpoint hypothesis"
                  : "Uncalibrated preset"),
        ),
      );
      r.append(
        l,
        button(
          "Use",
          () => {
            $("modal").close();
            commit({ member: i });
          },
          "",
        ),
      );
      box.append(r);
    });
    box.append(
      button("Overlay all forecasts", () => {
        show.ensemble = true;
        layerControls();
        $("modal").close();
        renderFrame();
      }),
    );
  }
  function chooseFile() {
    const box = modal("Open experiment");
    choice(
      box,
      "folder",
      "Open a local file",
      "World, saved session, metric capture (.json) or tracked points (.csv). Files stay local.",
      () => $("file").click(),
    );
    choice(
      box,
      "reset",
      "Reset to the synthetic example",
      "A branching harness with two moving grips, four models and a simulated reference.",
      () => safe(async () => mount(await resource("example.json"))),
    );
    choice(
      box,
      "compare",
      "Change a harness grip",
      "Recover a hidden starting point and compare possible branch rotations in a synthetic recording.",
      () => safe(async () => mount(await resource("beam.json"))),
    );
    choice(
      box,
      "compare",
      "Investigate a hidden support",
      "Can three earlier motions distinguish free space, a plane and a sphere? Compare with a MuJoCo simulation.",
      () => safe(async () => mount(await resource("fixture.json"))),
    );
    choice(
      box,
      "target",
      "Choose a tracking point",
      "Compare a simulated double fork with and without a delayed sensor. Eight movements calibrate this example.",
      () => safe(async () => mount(await resource("monitor.json"))),
    );
    choice(
      box,
      "target",
      "Cycle between markers",
      "Read one point every 10 ms on a simulated cable. Compare the other points with a grip-only estimate.",
      () => safe(async () => mount(await resource("scan.json"))),
    );
    choice(
      box,
      "compare",
      "Reach a target shape",
      "Two synthetic depth views. Try a new grip path and check whether the goal is reachable.",
      () => safe(async () => mount(await resource("shape.json"))),
    );
    choice(
      box,
      "help",
      "Capture your own cable",
      "Learn about stereo, CSV tracks and calibration.",
      help,
    );
  }
  function help() {
    const b = modal("Capture and controls");
    b.append(
      node(
        "p",
        "Capture at constant intervals with stable landmark IDs. Supply a trunk, branch roots and grip positions. The lab uses metres, seconds, and Z up.",
      ),
      node(
        "p",
        "Open a CSV with time_s,0.x,0.y,0.z,… or use the Python tools to triangulate rectified views. Open the resulting JSON here. Two frames initialize the model. Additional calibration experiments can change your model selection.",
      ),
      node(
        "code",
        "python3 -m forge.capture setup.json take.csv --out take.json",
      ),
      node(
        "p",
        "A single registered depth map, pinhole intrinsics and a binary rope mask can supply an inferred axis. A second pose can serve as a goal. Use the scale in metres per depth unit.",
      ),
      node(
        "code",
        "python3 -m forge.depth_lab work/pose --scale 0.001 --target work/goal --out work/reach.json",
      ),
      node(
        "p",
        "Orbit by dragging, shift-drag to pan, scroll to zoom, or press F to frame. Pick a bead to inspect its position. In Action, drag an imposed endpoint to offset a grip.",
      ),
      node(
        "p",
        "Space plays or pauses. Left and right step through frames outside the viewport. Inside it the arrows rotate the model. Export a session before closing this tab.",
      ),
    );
    const a = node("a", "Recording and calibration protocol");
    a.href =
      "https://github.com/nazeeh111/RealityForge/blob/main/docs/capture.md";
    a.target = "_blank";
    a.rel = "noopener";
    b.append(a);
  }
  function exports() {
    const b = modal("Export experiment");
    if (doc.scan && !F.changed(doc, c).edited) {
      choice(
        b,
        "down",
        "Sensor program",
        "Grip paths, first two poses and filter coefficients. Keep the separate log. Use forge.scan for a complete cycle and forge.delivery for a timed replay.",
        () => download(F.scanProgram(doc), "json", "program"),
      );
      choice(
        b,
        "chart",
        "Empty measurement schedule",
        "Frame numbers and marker IDs. Fill the XYZ columns in metres.",
        () => download(F.scanCSV(doc, false), "csv", "schedule"),
      );
      if (doc.arrivals)
        choice(
          b,
          "chart",
          "Timed sensor log",
          "Private arrival and capture ticks, marker IDs and measured positions in metres. Missing packets are omitted.",
          () => download(F.arrivalCSV(doc), "csv", "arrivals"),
        );
      else if (doc.observation || doc.stream)
        choice(
          b,
          "chart",
          "One-channel sensor log",
          "Private readings in capture order. Keep this CSV separate from the full observed motion.",
          () => download(F.scanCSV(doc, true), "csv", "stream"),
        );
    }
    if (archive()) {
      choice(
        b,
        "down",
        "Replayable observer",
        "Numeric fit, initial poses and anchor paths. Run with python3 -m forge.observer replay. The sensor stream is separate.",
        () => download(F.monitorProgram(doc), "json", "observer"),
      );
      choice(
        b,
        "chart",
        "Selected sensor log",
        "Private XYZ readings at P" +
          doc.monitor.point +
          " through the penultimate frame. Add --sensor to replay the assisted estimate.",
        () => download(F.sensorCSV(doc), "csv", "reading"),
      );
    } else if (c.member !== "scan")
      choice(
        b,
        "down",
        "Portable simulator",
        "Current model, initial poses and imposed paths. Free-marker outcomes are excluded.",
        () => {
          download(F.experiment(doc, c), "json", loaded() ? "loaded" : "model");
        },
      );
    choice(
      b,
      "chart",
      "Predicted motion",
      "Metric landmark trajectories at every sample. CSV, including the two initial frames.",
      () => {
        const header = [
          "time_s",
          ...doc.trial.start[0].flatMap((_, i) =>
            ["x", "y", "z"].map((k) => i + "." + k),
          ),
        ].join(",");
        download(
          [
            header,
            ...tracePoints().map((p, i) => [i * dt(), ...p.flat()].join(",")),
          ].join("\n") + "\n",
          "csv",
          "forecast",
        );
      },
    );
    choice(
      b,
      "down",
      "Save local session",
      "Contains your observations and current edits. Review permission before sharing.",
      () => {
        download(
          {
            format: "realityforge.session/1",
            document: doc,
            settings: c,
            frame,
            selected,
            show,
          },
          "json",
          "session",
        );
      },
    );
    choice(
      b,
      "down",
      "Grip path",
      "Boundary conditions with a driven flag per point. Not robot commands.",
      () => {
        const lines = ["time_s,marker,active,x_m,y_m,z_m"];
        job.trial.driver.forEach((p, f) =>
          p.forEach((v, i) => lines.push([f * dt(), i, ...v].join(","))),
        );
        download(lines.join("\n") + "\n", "csv", "boundary");
      },
    );
  }
  function compareRepeat() {
    const box = modal("Compare a follow-up recording");
    if (loaded() || c.member === "scan" || F.archive(doc, c)) {
      box.append(
        node(
          "p",
          "Switch to an editable 3D mechanical model or fitted hybrid first. Streaming estimates and loaded equilibrium models use different boundaries.",
        ),
      );
      return;
    }
    const proposal = F.frozenProgram(F.experiment(doc, c));
    const t = proposal.trial;
    const showRepeat = (result) =>
      F.repeatPanel(modal("Where did the forecast miss?"), result, {
        node,
        button,
        download,
        dialog: $("modal"),
      });
    const grip = t.driver[0].flatMap((v, i) => (v[0] ? [i] : []));
    box.append(
      node(
        "p",
        "Compare the selected model and grip program with a complete repeat. The original experiment stays open.",
      ),
      node(
        "strong",
        t.driver.length +
          " samples · " +
          Number((t.dt * 1000).toFixed(5)) +
          " ms · grips " +
          grip.join(", "),
      ),
      node(
        "p",
        "Use the same object, starting clock, point IDs and lab coordinates. The CSV columns must match this model. No unit, time or viewpoint alignment is inferred.",
      ),
      button("Save forecast inputs first", () =>
        download(proposal, "json", "repeat-model"),
      ),
    );
    const input = node("input");
    input.type = "file";
    input.id = "repeat-file";
    input.hidden = true;
    const source = node("select");
    source.id = "repeat-type";
    for (const [k, title] of [
      ["json", "Capture JSON · metres"],
      ["m", "XYZ CSV · metres"],
      ["mm", "XYZ CSV · millimetres"],
    ]) {
      const a = node("option", title);
      a.value = k;
      source.append(a);
    }
    const label = node("label", "Follow-up format", "field");
    label.htmlFor = "repeat-type";
    const message = node("p", null, "warning");
    message.setAttribute("role", "alert");
    box.append(
      label,
      source,
      input,
      button("Load follow-up", () => input.click(), "wide primary"),
      message,
    );
    let generation = 0;
    input.onchange = async (e) => {
      const file = e.target.files[0];
      e.target.value = "";
      if (!file) return;
      const stamp = ++generation,
        units = source.value;
      message.textContent = "";
      try {
        check(file.size <= 50 * 1024 * 1024, "Use a capture under 50 MB.");
        const text = await file.text();
        if (
          stamp !== generation ||
          !$("modal").open ||
          source.isConnected === false ||
          source.value !== units
        )
          return;
        showRepeat(
          F.compareRepeat(proposal, F.repeatCapture(proposal, text, units)),
        );
      } catch (error) {
        message.textContent = error.message;
      }
    };
    if (
      doc.source?.kind === "simulation" &&
      doc.observation &&
      !F.changed(doc, c).edited
    ) {
      box.append(
        node(
          "p",
          "Practice on this simulation with a deliberately mismatched grip command. Uses the original example mixture.",
        ),
        button("Try a 40 mm grip miss", () => showRepeat(F.missedGrip(doc))),
      );
    }
    box.append(
      node(
        "p",
        "For a prospective test, freeze and retain the forecast before capturing the repeat. This tool cannot verify specimen identity, reset or clock synchronization.",
      ),
    );
  }

  function inspect() {
    const pane = $("inspect");
    pane.replaceChildren();
    const t = job.trial;
    shot = null;
    const el = node("section");
    pane.append(el);
    if (!loaded()) {
      el.append(button("Compare a repeat", compareRepeat, "wide primary"));
      if (doc.observation && !F.changed(doc, c).action) {
        el.append(
          button("Can reweighting fix this?", () => {
            const revised = F.changed(doc, c).edited;
            const proposal = revised ? F.experiment(doc, c, false) : doc;
            const session = {
              format: proposal.format,
              units: proposal.units,
              up: proposal.up,
              trial: proposal.trial,
              world: proposal.world,
              observation: doc.observation,
              source: {
                kind: doc.source?.kind,
                synthetic: isSim(),
                edited: revised,
              },
              label: doc.label,
            };
            const box = modal("Can reweighting fix this?");
            if (revised)
              box.append(
                node(
                  "p",
                  "Using your edited hypotheses on the original recording. No new conditions were observed.",
                  "warning",
                ),
              );
            F.witnessPanel(box, session, {
              node,
              button,
              example: isSim(),
              jump: (f, i) => {
                $("modal").close();
                pick(i);
                seek(f);
                notice("P" + i + " · frame " + f + " · current forecast");
              },
              save: (object) =>
                download(object, "json", "verification.private"),
            });
          }),
        );
      } else if (doc.observation) {
        el.append(
          node(
            "p",
            "Restore the recorded action to test whether reweighting can explain the motion.",
          ),
        );
      }
    }
    el.append(node("h2", "Camera timing"));
    const canonical = doc.scan
      ? F.scanMarker(doc)
      : doc.monitor
        ? studyCenter()
        : F.referenceMarker(t);
    if (canonical !== selected && !t.driver[1][canonical][0])
      el.append(
        button("Use study marker P" + canonical, () => pick(canonical), "link"),
      );
    try {
      if (doc.scan && !doc.scan.score_ids.includes(selected))
        throw Error("Choose a marker outside the grip and sensor sets.");
      if (doc.monitor && !doc.monitor.score_ids.includes(selected))
        throw Error(
          "Choose an interior landmark. Junctions, anchors and tips are excluded here.",
        );
      const leading =
        doc.monitor &&
        t.chains
          .slice(1)
          .filter(
            (p) =>
              p[0] ===
              t.chains[0].find((i) =>
                t.chains.slice(1).some((x) => x[0] === i),
              ),
          ).length > 1;
      shot = F.schedule(
        leading ? { ...t, frame: [...t.frame].reverse() } : t,
        tracePoints(),
        selected,
      );
    } catch (e) {
      el.append(node("p", e.message));
      return;
    }
    const time = (i) => (i * t.dt).toFixed(2) + " s";
    const plan = shot;
    const row = (label, v, section = el) => {
      const r = node("div", null, "rankrow");
      r.append(node("span", label), node("strong", v));
      section.append(r);
    };
    el.append(
      node(
        "p",
        "Photograph P" +
          selected +
          " nearest the blue target, 100 mm left of the starting grip line and 40 mm below the marker. Start at " +
          time(plan.from) +
          ".",
      ),
    );
    if (observing()) {
      el.append(
        node(
          "p",
          "Retrospective only. This curve uses a continuing stream of measured positions. An advance camera schedule would need future readings. The first-hit rule below uses only readings available at each step.",
          "warning",
        ),
      );
    }
    row("Best predicted time", time(plan.index));
    row("Predicted distance", fmt(plan.predicted_mm) + " mm");
    el.append(button("Go to predicted frame", () => seek(plan.index)));
    const times = result.runs.map((x) => F.schedule(t, x.xyz, selected).index);
    if (times.length > 1)
      el.append(
        node(
          "p",
          "Mechanical alternatives choose " +
            time(Math.min(...times)) +
            " to " +
            time(Math.max(...times)) +
            ". This range omits model error.",
        ),
      );
    el.append(
      observing()
        ? node(
            "p",
            doc.scan
              ? "Choose Grips only in Model for an advance schedule."
              : "Choose Anchors in Model to export an advance schedule.",
          )
        : button("Export camera plan", () =>
            download(
              {
                format: "realityforge.trigger/1",
                units: "m",
                up: "z",
                dt: t.dt,
                ...plan,
              },
              "json",
              "camera",
            ),
          ),
    );
    const check = node("section");
    check.append(node("h3", "Check the choice"));
    pane.append(check);
    const observed =
      doc.observation && !F.changed(doc, c).simulation
        ? F.grade(plan, doc.observation)
        : null;
    if (observed) {
      check.append(
        node(
          "p",
          isSim()
            ? "Compared with a simulated reference."
            : "Compared with the supplied observation. A fitted or edited comparison is descriptive.",
        ),
      );
      row("At predicted time", fmt(observed.selected_mm) + " mm", check);
      row("Closest available", fmt(observed.oracle_mm) + " mm", check);
      row("Extra distance", fmt(observed.trigger_mm) + " mm", check);
      check.append(
        button("See closest at " + time(observed.best), () =>
          seek(observed.best),
        ),
      );
    } else
      check.append(
        node(
          "p",
          "No matching recording for this forecast. Test the motion before interpreting the schedule.",
        ),
      );
    if (loaded()) cameraPanel(pane, observed);
    const live = node("section");
    live.append(
      node("h3", "With no advance schedule"),
      node(
        "p",
        "Trigger on the first prediction within 70 mm, or at the last frame if none qualifies.",
      ),
    );
    row(
      plan.threshold_reached ? "First match" : "Fallback",
      time(plan.online),
      live,
    );
    if (observed) row("Extra distance", fmt(observed.online_mm) + " mm", live);
    live.append(button("Show this frame", () => seek(plan.online)));
    pane.append(live);
    const clearance = node("section");
    pane.append(clearance);
    clearance.append(
      node("h3", "Vertical clearance"),
      node(
        "p",
        "Inspect a virtual limit 50 mm below the lowest free point at the start. A negative distance indicates a crossing. The limit exerts no force.",
      ),
    );
    row("Predicted minimum", fmt(plan.clearance_mm) + " mm", clearance);
    if (observed)
      row("Reference minimum", fmt(observed.clearance_mm) + " mm", clearance);
    clearance.append(button("Go to lowest point", () => seek(plan.frameLow)));
  }
  function applyReading(plan, event) {
    if (!plan || plan !== activePlan)
      throw Error("The plan changed. Compare the moves again.");
    const { weights, receipt } = F.assimilate(c.weights, plan.probe, event);
    const receipts = [...(c.receipts || []), receipt];
    commit({ weights, receipts, evidence: receipts.length, member: "mean" });
    notice("Observation applied. Compare the moves again.");
  }
  $("reading").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    const plan = activePlan;
    try {
      check(plan?.probe, "Compare the moves again.");
      check(
        file.size <= 32 * 1024 * 1024,
        "Choose a converted JSON capture under 32 MiB.",
      );
      const capture = JSON.parse(await file.text());
      const probe = plan.probe;
      const trial = F.experiment(doc, probe.action.settings).trial;
      const value = F.reading(capture, trial, probe);
      const identity = new TextEncoder().encode(JSON.stringify(capture.xyz));
      check(
        globalThis.crypto?.subtle,
        "File matching needs a browser with local SHA-256 support.",
      );
      const digest = Array.from(
        new Uint8Array(await crypto.subtle.digest("SHA-256", identity)),
        (i) => i.toString(16).padStart(2, "0"),
      ).join("");
      check(
        !(c.receipts || []).some((r) => r.sha256 === digest),
        "This capture was already used.",
      );
      check(plan === activePlan, "Recompute the plan first.");
      const panel = modal("Review follow-up trial");
      panel.append(
        node(
          "p",
          "P" +
            probe.mark +
            " read " +
            value.measurement_mm.toFixed(2) +
            " mm, " +
            (value.above ? "above" : "at or below") +
            " the proposed threshold.",
        ),
        node(
          "p",
          "Maximum reset discrepancy " +
            fmt(value.max_start_mm) +
            " mm. Maximum grip discrepancy " +
            fmt(value.max_grip_mm) +
            " mm.",
        ),
        node(
          "p",
          "Verify the same specimen, loading, coordinate frame and fixtures. Only the binary result changes model weights.",
        ),
        button("Apply this reading", () => {
          $("modal").close();
          applyReading(plan, { ...value, kind: "capture", sha256: digest });
        }),
      );
    } catch (err) {
      notice(err.message, true);
    }
  };
  function challenge(displayed, automatic = false) {
    const current = () =>
      check(
        displayed && displayed === activePlan,
        "Recompute the moves first.",
      );
    current();
    const data = F.probeTable(displayed, doc, c, selected);
    F.challengePanel(modal("Test a missing support"), data, {
      node,
      button,
      automatic,
      dialog: $("modal"),
      save: (object, name) => {
        current();
        download(object, "json", name);
      },
      program: (i) => {
        current();
        return F.experiment(doc, displayed.plans[i].settings, false).trial;
      },
      preview: (i, frame) => {
        current();
        $("modal").close();
        commit({ ...displayed.plans[i].settings, member: "mean" });
        panel("action");
        seek(frame);
      },
    });
  }
  $("tryShelf").onclick = () =>
    safe(() => {
      check(!loaded(), "Use a support model for this check.");
      plan();
      challenge(activePlan, true);
    });
  function plan() {
    stop();
    if (loaded()) return beamPlan();
    activePlan = F.plan(doc, c, selected);
    const { decision, plans, probe, robust, rank, duration, removed } =
      activePlan;
    const displayed = activePlan;
    const block = $("advice");
    block.replaceChildren();
    const list = node("section");
    list.append(
      node(
        "p",
        "Probe caution. In a separate MuJoCo test, doing no probe had lower average regret than each decision-based probe. Verify the reset and error assumptions.",
        "warning",
      ),
    );
    list.append(
      node("h2", rank.title + " · " + fmt(decision.risk) + " mm"),
      node(
        "p",
        "Lowest weighted target distance over the final 120 ms. Perfect information could save " +
          fmt(decision.regret) +
          " mm.",
      ),
    );
    for (const a of [...plans].sort((a, b) => a.risk - b.risk)) {
      const r = node("div", null, "rankrow");
      r.append(node("span", a.title), node("strong", fmt(a.risk) + " mm"));
      list.append(r);
    }
    if (removed)
      list.append(
        node("p", removed + " moves excluded by a trunk-length check."),
      );
    list.append(
      button("Preview " + rank.title.toLowerCase(), () => {
        commit(rank.settings);
        panel("action");
        seek(0);
        play();
      }),
    );
    list.append(
      button(
        "Is a reading worth it?",
        () => {
          check(displayed === activePlan, "Recompute the moves first.");
          const data = F.probeTable(displayed, doc, c, selected);
          F.instrumentPanel(modal("Is a reading worth it?"), data, {
            node,
            button,
            save: (file) => download(file, "json", "instrument"),
            preview: (index, frame) => {
              check(displayed === activePlan, "Recompute the moves first.");
              $("modal").close();
              commit({ ...plans[index].settings, member: "mean" });
              panel("action");
              seek(frame);
            },
          });
        },
        "wide primary",
      ),
    );
    if (plans.length > 1 && c.weights.filter((w) => w > 0).length >= 2)
      list.append(
        button("Compare two readings", () => {
          check(displayed === activePlan, "Recompute the moves first.");
          const data = F.probeTable(displayed, doc, c, selected);
          F.offsetPanel(modal("Compare two readings"), data, {
            node,
            button,
            save: (file) => download(file, "json", "paired-test"),
            preview: (index, frame) => {
              check(displayed === activePlan, "Recompute the moves first.");
              $("modal").close();
              commit({ ...plans[index].settings, member: "mean" });
              panel("action");
              seek(frame);
            },
          });
        }),
      );
    list.append(button("Test a missing support", () => challenge(displayed)));
    block.append(list);
    const b = node("section");
    b.append(node("h3", "Next measurement"));
    if (!probe)
      b.append(
        node(
          "p",
          "No tested binary observation changes the preferred action. Try another target or another free landmark.",
        ),
      );
    else {
      const { action, mark, frame: f, axis, th, p, value } = probe;
      const title =
        "P" + mark + " · " + "XYZ"[axis] + " > " + th.toFixed(2) + " mm";
      b.append(
        node(
          "p",
          action.title +
            " from reset over " +
            duration.toFixed(2) +
            " s. Read at " +
            (f * dt()).toFixed(2) +
            " s.",
        ),
        node("strong", title),
        node(
          "p",
          "Estimated saving " +
            value.toFixed(2) +
            " mm, assuming uniform ±6 mm readout error. Weights and model mismatch can reverse this ranking.",
        ),
        button("Export measurement plan", () =>
          download(
            {
              format: "realityforge.probe/1",
              marker: mark,
              frame: f,
              axis: "xyz"[axis],
              threshold_mm: th,
              uniform_half_width_mm: 6,
              trial: F.experiment(doc, action.settings).trial,
            },
            "json",
            "probe",
          ),
        ),
        node(
          "p",
          "Enter a result only after a separate, matched measurement. This updates the model weights.",
        ),
      );
      b.append(
        button("Check follow-up capture", () => $("reading").click()),
        node("p", "Or record the comparator result manually."),
      );
      for (const [yes, label] of [
        [true, "Above threshold"],
        [false, "At or below"],
      ])
        b.append(
          button(label, () => {
            applyReading(displayed, { kind: "manual", above: yes });
          }),
        );
    }
    block.append(b);
    const safety = node("section");
    safety.append(node("h3", "Allow for sensor bias"));
    if (!robust) {
      safety.append(
        node(
          "p",
          "With up to 12 mm of bias per model, no test improves the worst expected cost. Keep the original move.",
        ),
      );
    } else {
      const { mark, frame: f, axis, th, no, yes, value, action } = robust;
      safety.append(
        node(
          "p",
          action.title +
            " from reset. At " +
            (f * dt()).toFixed(2) +
            " s, measure P" +
            mark +
            " on " +
            "XYZ"[axis] +
            ".",
        ),
        node("strong", "Above " + th.toFixed(2) + " mm → " + plans[yes].title),
        node("p", "Otherwise → " + plans[no].title),
        node(
          "p",
          "After the reading, reset before the chosen move. Estimated saving " +
            value.toFixed(2) +
            " mm with ±12 mm bias per model and uniform ±6 mm noise. This assumes the simulated target distances are correct.",
        ),
        button("Export two-way plan", () =>
          download(
            {
              format: "realityforge.policy/1",
              marker: mark,
              frame: f,
              axis: "xyz"[axis],
              threshold_mm: th,
              bias_mm: 12,
              uniform_half_width_mm: 6,
              probe: F.experiment(doc, action.settings).trial,
              above: F.experiment(doc, plans[yes].settings).trial,
              otherwise: F.experiment(doc, plans[no].settings).trial,
            },
            "json",
            "policy",
          ),
        ),
      );
    }
    block.append(safety);
    const confidence = node("section");
    confidence.append(
      node("h3", "If the models are wrong"),
      node(
        "p",
        "Allow each target distance to be off by 4 mm and move 10% of the weight to any model. Keep uniform ±6 mm sensor noise and up to 12 mm bias.",
      ),
    );
    const strict = displayed.conservative;
    if (!strict)
      confidence.append(
        node("strong", "Skip the extra trial"),
        node(
          "p",
          "No reading justifies changing the original move under these assumptions.",
        ),
      );
    else {
      const { mark, frame: f, axis, action, threshold, yes, no, gain } = strict;
      confidence.append(
        node(
          "strong",
          action.title + " → measure P" + mark + " on " + "XYZ"[axis],
        ),
        node(
          "p",
          "Read at " +
            (f * dt()).toFixed(2) +
            " s. Reset before the next move. Above " +
            threshold.toFixed(3) +
            " mm choose " +
            plans[yes].title +
            ". Otherwise choose " +
            plans[no].title +
            ".",
        ),
        node(
          "p",
          "Conditional lower bound on expected saving " +
            gain.toFixed(2) +
            " mm. Larger errors or an unlisted world invalidate it. Trial cost is excluded.",
        ),
        button("Export guarded plan", () =>
          download(
            {
              format: "realityforge.policy/1",
              marker: mark,
              frame: f,
              axis: "xyz"[axis],
              threshold_mm: threshold,
              bias_mm: 12,
              uniform_half_width_mm: 6,
              loss_error_mm: 4,
              contamination: 0.1,
              probe: F.experiment(doc, action.settings).trial,
              above: F.experiment(doc, plans[yes].settings).trial,
              otherwise: F.experiment(doc, plans[no].settings).trial,
            },
            "json",
            "guarded",
          ),
        ),
      );
    }
    block.append(confidence);
  }
  $("optimize").onclick = () => safe(plan);
  $("open").onclick = chooseFile;
  $("export").onclick = exports;
  $("dismiss").onclick = () => $("modal").close();
  $("help").onclick = $("shortcuts").onclick = help;
  $("info").onclick = () => {
    const b = modal("Source details");
    b.append(
      node("p", doc.source?.label || "Local file"),
      node("p", doc.source?.note || "No further source description supplied."),
    );
    if (doc.source?.kind === "depth") {
      b.append(
        node(
          "p",
          String(doc.source.orientation || "Gravity orientation assumed") +
            ". The fitted radius is " +
            fmt(Number(doc.source.inferred_radius_mm)) +
            " mm.",
        ),
      );
      if (doc.shape_goal)
        b.append(
          node(
            "p",
            "The second shape was translated to align lower endpoints. Landmark identity is assumed by normalized arclength. The recorded path between the two shapes is unknown.",
          ),
        );
    }
    if (c.receipts?.length) {
      b.append(node("h3", "Follow-up readings"));
      for (const r of c.receipts)
        b.append(
          node(
            "p",
            r.kind +
              " · " +
              r.action +
              " · P" +
              r.marker +
              " " +
              r.axis +
              " · " +
              (r.above ? "above" : "at or below") +
              " " +
              Number(r.threshold_mm).toFixed(2) +
              " mm",
          ),
        );
    }
    if (doc.source?.sha256)
      b.append(node("code", "SHA-256 " + doc.source.sha256));
    b.append(
      node(
        "p",
        "The connecting tubes and grip hardware illustrate an assumed shape. A hollow node is a generated point. No contact forces were measured.",
      ),
      node(
        "p",
        loaded()
          ? "A violet diamond marks a missing starting point. Violet arcs show how the tips can move if the assumed roll changes. Errors in the rest of the model can move the tips outside these arcs."
          : "Model weights reflect the chosen candidates and fit. The mechanisms can agree on observed motion and disagree on a new action.",
      ),
    );
  };
  function setupCSV(file, text) {
    const data = F.metricCSV(text);
    const box = modal("Reconstruct cable");
    box.append(
      node(
        "p",
        data.n +
          " points · " +
          data.xyz.length +
          " frames · " +
          (1 / data.dt).toFixed(1) +
          " Hz. Use a stable origin with Z up.",
      ),
    );
    function field(title, type, value) {
      const label = node("label", title, "dataField"),
        el = node(type);
      el.value = value;
      label.append(el);
      box.append(label);
      return el;
    }
    const title = field(
      "Trial name",
      "input",
      file.name.replace(/\.csv$/i, ""),
    );
    const units = field("Position units", "select", "");
    for (const [v, name] of [
      [1, "Metres"],
      [0.001, "Millimetres"],
    ]) {
      const option = node("option", name);
      option.value = v;
      units.append(option);
    }
    const paths = field(
      "Trunk and branches",
      "textarea",
      data.xyz[0].map((_, i) => i).join(", "),
    );
    paths.rows = 3;
    box.append(
      node(
        "p",
        "One chain per line. Each branch starts with its attachment ID on an earlier chain.",
      ),
    );
    const gr = field("Imposed point IDs", "input", "0, " + (data.n - 1));
    box.append(
      node(
        "p",
        "The first two frames initialize the model. Only the grip paths drive it. Confirm the index order and units before comparing.",
      ),
    );
    const message = node("p", "", "warning");
    message.setAttribute("role", "alert");
    const capture = () =>
      F.toCapture(
        data,
        title.value,
        paths.value,
        gr.value,
        Number(units.value),
      );
    box.append(
      message,
      button(
        "Open reconstruction",
        () => {
          try {
            mount(capture());
            $("modal").close();
          } catch (error) {
            message.textContent = error.message;
          }
        },
        "primary wide",
      ),
      button("Save converted capture", () => {
        try {
          const c = capture();
          F.fromCapture(c);
          download(c, "json", "capture");
        } catch (error) {
          message.textContent = error.message;
        }
      }),
    );
  }
  $("file").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    try {
      check(file.size <= 32 * 1024 * 1024, "Choose a file under 32 MiB");
      if (/\.csv$/i.test(file.name)) {
        setupCSV(file, await file.text());
        return;
      }
      const data = JSON.parse(await file.text());
      if (data.format === "realityforge.session/1") {
        F.validate(data.document);
        const member = data.settings?.member;
        check(
          F.isBeam(data.document)
            ? ["translate", "local", "left", "distributed", "right"].includes(
                member,
              )
            : member === "mean" ||
                !!F.archive(data.document, data.settings) ||
                (member === "scan" &&
                  data.document.scan &&
                  (data.document.observation ||
                    data.document.stream ||
                    data.document.arrivals) &&
                  !F.changed(data.document, data.settings).edited) ||
                (member === "hybrid" &&
                  (data.document.world.correction ||
                    data.document.world.drift) &&
                  !F.changed(data.document, data.settings).edited) ||
                (Number.isInteger(member) &&
                  member >= 0 &&
                  member < data.document.world.members.length),
          "Unknown active model",
        );
        check(
          Number.isInteger(data.selected) && Number.isInteger(data.frame),
          "Invalid playback state",
        );
        const candidate = F.experiment(data.document, data.settings, false);
        F.validate(candidate);
        F.replay(candidate);
        mount(data.document);
        c = data.settings;
        show = { ...show, ...data.show };
        pick(
          Math.round(
            clip(
              Number(data.selected) || 0,
              0,
              candidate.trial.start[0].length - 1,
            ),
          ),
        );
        simulate();
        seek(Number(data.frame) || 0);
        layerControls();
      } else mount(data);
    } catch (err) {
      notice("Could not open this file. " + err.message, true);
    }
  };
  $("showWorlds").onclick = showModels;
  $("member").onchange = (e) =>
    commit({
      member: /^\d+$/.test(e.target.value)
        ? Number(e.target.value)
        : e.target.value,
    });
  $("point").onchange = (e) => pick(Number(e.target.value));
  $("span").onchange = (e) =>
    commit({ span: Number(e.target.value), section: 1 });
  $("pin").onclick = () =>
    commit({
      pins: c.pins.includes(selected)
        ? c.pins.filter((i) => i !== selected)
        : [...c.pins, selected],
    });
  $("materialReset").onclick = () => commit({ bend: 1, drag: 1 });
  $("clearAction").onclick = () => commit({ ...F.actionDefaults(), pins: [] });
  $("reset").onclick = () => {
    saveUndo();
    stop();
    c = F.defaults(doc);
    activePlan = null;
    simulate();
    view.fit(job.trial, tracePoints(), doc.shape_goal);
    renderFrame();
  };
  $("undo").onclick = () => {
    if (!history.length) return;
    stop();
    c = history.pop();
    activePlan = null;
    simulate();
  };
  for (const k of ["ground", "obstacle", "self", "release", "forceSupport"])
    $(k).onchange = (e) => commit({ [k]: e.target.checked });
  for (const k of ["grip", "program", "profile"])
    $(k).onchange = (e) =>
      commit({ [k]: k === "grip" ? Number(e.target.value) : e.target.value });
  $("play").onclick = play;
  $("rewind").onclick = () => seek(0);
  $("step").onclick = () => seek(frame + 1);
  $("scrub").oninput = (e) => seek(+e.target.value);
  $("repeat").onclick = () => {
    const e = $("repeat");
    e.setAttribute("aria-pressed", e.getAttribute("aria-pressed") !== "true");
  };
  $("drawer").onclick = () => $("side").classList.toggle("open");
  $("hideSide").onclick = () => $("side").classList.remove("open");
  $("zoomIn").onclick = () => view.zoomBy(1.2);
  $("zoomOut").onclick = () => view.zoomBy(1 / 1.2);
  $("fit").onclick = () => {
    view.fit(job.trial, tracePoints(), doc.shape_goal);
    view.draw();
  };
  for (const b of $all("[data-view]"))
    b.onclick = () => {
      $all("[data-view]").forEach((el) =>
        el.setAttribute("aria-pressed", el === b),
      );
      angle = b.dataset.view;
      view.home(angle);
      view.draw();
    };
  for (const b of $all("[data-tab]")) b.onclick = () => panel(b.dataset.tab);
  new ResizeObserver(() => {
    if (trace.length) plot();
  }).observe($("trace"));
  window.onkeydown = (e) => {
    if (e.key === "Escape") $("side").classList.remove("open");
    if (
      !doc ||
      $("modal").open ||
      ["INPUT", "BUTTON", "SELECT"].includes(e.target.tagName)
    )
      return;
    if (e.code === "Space") {
      e.preventDefault();
      play();
    }
    if (e.target.id !== "view" && ["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      seek(frame + (e.key === "ArrowLeft" ? -1 : 1));
    }
    if (e.key.toLowerCase() === "f") $("fit").click();
  };
  async function resource(name) {
    const file = window.RF_FILES?.[name];
    if (file) {
      const bytes = Uint8Array.from(atob(file), (c) => c.charCodeAt(0));
      return name.endsWith("json")
        ? JSON.parse(new TextDecoder().decode(bytes))
        : bytes;
    }
    const res = await fetch(name);
    if (!res.ok) throw Error("Cannot load " + name);
    return name.endsWith("json") ? res.json() : res.arrayBuffer();
  }
  async function start() {
    const [cpu, blood, probe, beam, banks, witness] = await Promise.all([
      resource("solver.wasm"),
      resource("decision.wasm"),
      resource("probe.wasm"),
      resource("beam.wasm"),
      resource("banks.wasm"),
      resource("witness.wasm"),
    ]);
    await Promise.all([
      F.init(cpu, blood, probe),
      F.initBeam(beam),
      F.initBanks(banks),
      F.initWitness(witness),
    ]);
    let data;
    try {
      data = await resource("session.json");
    } catch {
      data = await resource("example.json");
    }
    mount(data);
  }
  start().catch((e) => {
    notice(e.message, true);
    set(
      "subtitle",
      "Open the packaged HTML or start the included local server.",
    );
  });
})(window.Forge);
