(function (root) {
  "use strict";
  const K = root.RF_TABLE,
    $ = (id) => document.getElementById(id),
    letter = "ABCD",
    all = ["bow", "drag", "constraint", "memory", "dx", "dy", "turn", "onset"];
  const explanations = {
    weighted:
      "The 24 model responses are averaged with their opening image weights after 3 s. An average can violate the laws of individual rods.",
    measured:
      "The reading changes only the weights after acquisition. Violet shows the same mixture before the reading. A change in forecast does not imply better accuracy.",
    fitted:
      "The rod runs with default settings through 3 s. Later samples use the law with the lowest image cost in the opening 3 s, with the observed end positions. The alternative is the default rod.",
    live: "Recompute in the browser from two initial poses and the imposed fixtures. Bend, restraint and table drag change the solve.",
    paired:
      "Two tracked starting poses. Add errors from eight earlier takes matched by fixture position and delayed camera angles.",
    joint:
      "Start from the most supported route in the opening frame. Later interior measurements are withheld.",
    selected:
      "One XY coordinate in the first frame reweights alternative routes. Other points remain inferred.",
    scan: "Two tracked starts and one optical strip per tick. The detector returns one offset or a miss. Its correction starts at the next tick.",
    recovery:
      "One image supplies the start. One delayed optical strip per tick corrects the reconstructed response.",
    grips:
      "Two tracked starts. Estimate turns from earlier recordings. No camera input during this rollout.",
    springs:
      "The release’s spring model runs from two tracked starts and fixture positions. No fitted test parameters.",
  };
  let run,
    state,
    cache = new Map(),
    redraw,
    pointer,
    playId,
    started,
    base,
    token = 0,
    editId;
  function say(text = "") {
    $("notice").textContent = text;
    $("notice").hidden = !text;
  }
  function option(value, text) {
    const el = document.createElement("option");
    el.value = value;
    el.textContent = text;
    return el;
  }
  function populate(s) {
    const { doc } = s,
      h = doc.hypotheses;
    $("method").replaceChildren(
      ...["live", ...Object.keys(doc.paths)].map((k) => option(k, K.label[k])),
    );
    $("shapes").hidden = !h;
    controlsReading(s);
    $("modelCard").hidden = !doc.identification;
    if (doc.identification) {
      const { ranked } = doc.identification;
      const prior = doc.inspection?.weights ?? ranked.map((q) => q.weight);
      const order = ranked.map((_, i) => i).sort((a, b) => prior[b] - prior[a]);
      const n = 1 / K.sum(prior.map((q) => q * q));
      $("profile").replaceChildren(
        ...order.map((i) => {
          const { law } = ranked[i];
          return option(
            String(i),
            (100 * prior[i]).toFixed(1) +
              "% · " +
              { slide: "Sliding", slider: "Stick/slip", viscous: "Viscous" }[
                law.law
              ] +
              " · " +
              law.drag.toFixed(3) +
              " / " +
              law.hub +
              " / " +
              Math.round(law.memory * 100) +
              "%",
          );
        }),
      );
      $("profile").value = String(order[0]);
      $("fitSummary").textContent =
        (doc.inspection && !doc.inspection.incompatible
          ? "After the reading, "
          : "After calibration, ") +
        n.toFixed(1) +
        " effective choices out of 24. Rows show weight, resistance, drag, restraint and retained curvature.";
    }
    const entries = [
      option(
        "observed",
        doc.kind === "synthetic"
          ? "Simulated start"
          : doc.kind === "camera"
            ? "Inferred from frame 0"
            : "Supplied two poses",
      ),
    ];
    if (h) {
      entries.push(
        ...h.shapes
          .slice(0, 8)
          .map((_, i) =>
            option(
              String(i),
              "Route " +
                (i + 1) +
                " · " +
                (h.weight[i] * 100).toFixed(1) +
                "% weight",
            ),
          ),
      );
      entries.push(option("average", "Weighted shape"));
      if (doc.observations)
        entries.push(option("updated", "Updated from one point"));
      const [c, j] = h.query;
      $("measure").textContent = "Use stored " + letter[c] + j + " position";
      $("pointNote").textContent =
        "Check " +
        letter[c] +
        j +
        " at tick 0. One XY point updates all weights under an assumed 5 mm noise scale.";
    }
    $("route").replaceChildren(...entries);
    $("measure").disabled = !doc.observations;
    $("format").querySelector('[value="capture"]').disabled = !doc.observations;
    $("seek").max = $("onset").max = String(doc.program.ends.length - 1);
    $("length").textContent =
      (0.25 * (doc.program.ends.length - 1)).toFixed(2) + " s · 4 Hz";
    $("heading").textContent = doc.title;
    $("source").textContent =
      (doc.kind === "synthetic"
        ? "This is a simulated example with an alternate contact law."
        : doc.kind === "program"
          ? "The program contains no measured response."
          : doc.kind === "camera"
            ? "The camera supplies all five fixture positions and the starting route. The second pose follows the movement of the ends. " +
              (doc.observations
                ? "Reference points come from a separate tracker. Only points you request can change the estimate."
                : "No reference coordinates were supplied.") +
              " Warnings reflect tracking quality and can miss errors."
            : "A local recording supplies the comparison. Its reference positions may have tracking errors.") +
      " Socket rotations are " +
      doc.turn_source +
      ". Thickness, handle geometry and out-of-plane behavior are unmeasured." +
      (Number.isFinite(doc.projection_rms)
        ? " The fitted calibration has an RMS residual of " +
          doc.projection_rms.toFixed(2) +
          " pixels on its own targets."
        : "");
    if (doc.kind === "clip") {
      const z = doc.capture;
      $("source").textContent =
        (z.source === "example"
          ? "A synthetic pixel pattern exercises the reader. "
          : "The local movie supplies two tracked ends. ") +
        "Opening separation " +
        z.mm.toFixed(1) +
        (z.survey
          ? " mm derived from the " +
            z.survey.width +
            " × " +
            z.survey.height +
            " mm rectangle. Coordinates assume a flat table. The first trace"
          : " mm. Scale assumes a flat table and an overhead camera. The first trace") +
        (z.waypoint ? " uses your guide" : " is inferred") +
        " and the second pose uses the observed end displacements. Turns are assumed zero. Browser seeks approximate a 4 Hz clock. No free-point tracking reference is available.";
    }
    $("anchorBox").hidden = doc.kind !== "camera";
    if (doc.kind === "camera") {
      const a = doc.alignment,
        errors = K.projects.plugErrors(doc);
      $("useHub").hidden = !doc.observations;
      $("undoHub").hidden = !a;
      $("hubX").value = $("hubY").value = "";
      const origin = doc.program.ends[0][0][0];
      $("hubX").placeholder = (1000 * origin[0]).toFixed(1);
      $("hubY").placeholder = (1000 * origin[1]).toFixed(1);
      const label = a
        ? "Aligned using one " +
          (a.source === "tracker" ? "tracked" : "entered") +
          " hub position. "
        : "Camera origin. ";
      $("hubReport").textContent =
        label +
        (errors
          ? "Other four plugs over the full replay, mean discrepancy " +
            errors[0].toFixed(2) +
            (a ? " → " + errors[1].toFixed(2) : "") +
            " mm. The tracker can also be wrong."
          : "No separate plug positions for a check.");
      if (doc.estimator === "moving-line/1")
        $("source").textContent +=
          " First-frame local contrast and a moving scan line. The line can return the wrong wire.";
      if (a)
        $("source").textContent +=
          " " +
          label +
          "The origin change is included in the displayed errors.";
    }
    if (doc.kind === "clip" && doc.capture.ridge)
      $("source").textContent += " The opening trace uses local contrast.";
    $("restore").textContent =
      root.RF_TABLE_DATA.kind === "synthetic"
        ? "Reopen synthetic example"
        : "Reopen bundled recording";
  }
  let previous = null;
  function load(doc, frames = []) {
    K.session(doc);
    if (frames.length)
      K.check(
        frames.length === doc.program.ends.length && doc.plane,
        "Check the camera and frame count.",
      );
    // Verify that the proposed start can be simulated before changing the active document.
    run(doc.program);
    previous = null;
    $("returnBar").hidden = true;
    pause();
    cache.clear();
    pointer = null;
    token++;
    const tick = Math.round((doc.program.ends.length - 1) * 0.43);
    state = {
      doc,
      frames,
      selected: doc.program.start[0].length === 1 ? 0 : 1,
      handle: doc.program.start[0].length === 1 ? 0 : 1,
      selectedNode: 8,
      tick: Math.max(2, tick),
      photoMode: frames.length > 0,
      showGap: false,
      extent: null,
      seedId: "observed",
      flagged:
        doc.kind === "clip"
          ? doc.capture.notes
              .map((pair, i) =>
                pair.some((v) => v && v !== "initial point") ? i : -1,
              )
              .filter((v) => v >= 0)
          : doc.kind === "camera"
            ? doc.warning
                .map((r, i) => (r.some(Boolean) ? i : -1))
                .filter((v) => v >= 0)
            : [],
    };
    const solo = doc.program.start[0].length === 1;
    $("handle").replaceChildren(
      ...(solo
        ? [option("-1", "First end · 0"), option("0", "Last end · 15")]
        : [
            option("-1", "Shared hub"),
            ...[0, 1, 2, 3].map((i) => option(String(i), "Plug " + letter[i])),
          ]),
    );
    $("leads").hidden = solo;
    $("closest").textContent = solo ? "Closest bend" : "Closest pair";
    populate(state);
    reset();
  }
  function values() {
    const law = state.doc.program.law;
    for (const name of all) {
      $(name).value = String(
        { drag: law.drag, constraint: law.plug, memory: law.memory, onset: 2 }[
          name
        ] ?? 0,
      );
    }
    $("material").value = law.law;
    $("route").value = "observed";
    $("handle").value = String(state.selected);
    state.handle = state.selected;
    state.seedId = "observed";
    state.editedFields = new Set();
    state.bends = state.doc.program.start[0].map(() => 0);
    state.sides = state.doc.program.branch?.slice() ?? state.bends.slice();
    state.probe = null;
  }
  function selectSeed() {
    // Keep the same initial information when leaving a stored prediction
    // for an interactive, purely mechanical change.
    const selected = $("method").value;
    state.seedId = state.doc.hypotheses
      ? selected === "selected"
        ? "updated"
        : ["joint", "recovery"].includes(selected)
          ? "0"
          : "observed"
      : "observed";
    $("route").value = state.seedId;
  }
  function reset() {
    pause();
    clearPlan();
    values();
    state.showGap = false;
    state.assumedLaw = null;
    if (state.doc.identification)
      $("profile").value = $("profile").children[0].value;
    $("ref").checked = true;
    $("other").checked = !!state.doc.program.branch;
    $("method").value = state.doc.paths.recovery
      ? "recovery"
      : state.doc.paths.fitted
        ? "fitted"
        : "live";
    selectSeed();
    $("format").value = $("method").value === "live" ? "program" : "prediction";
    refresh();
  }
  function pressed(el, v) {
    el.setAttribute("aria-pressed", String(!!v));
  }
  function chooseVideo(on) {
    state.photoMode = !!(on && state.frames.length && !state.edited);
    $("video").disabled = !state.frames.length || state.edited;
    $("video").title = !state.frames.length
      ? "This session has no embedded footage."
      : state.edited
        ? "Clear the move to restore the recorded comparison."
        : "Projected camera overlay";
    pressed($("video"), state.photoMode);
    pressed($("grid"), !state.photoMode);
    paint();
  }
  function loadFrame(j) {
    if (!state.photoMode || j >= state.frames.length) return;
    if (cache.has(j)) return cache.get(j);
    const generation = token;
    const img = new Image(),
      record = { image: null };
    cache.set(j, record);
    img.onload = () => {
      if (generation !== token) return;
      record.image = img;
      if (j === state.tick) paint();
    };
    img.onerror = () => {
      if (generation === token) {
        chooseVideo(false);
        say("Could not decode frame " + j + ". Switched to the table view.");
      }
    };
    img.src = "data:image/jpeg;base64," + state.frames[j];
    return record;
  }
  function paint() {
    if (!state || !state.path) return;
    if (redraw != null) cancelAnimationFrame(redraw);
    redraw = requestAnimationFrame(() => {
      redraw = null;
      const s = state,
        t = s.tick,
        b = s.assessment,
        method = s.method;
      const p = b.pairs[t];
      s.pair = p;
      $("seek").value = String(t);
      $("moveOpen").disabled =
        s.invalid ||
        s.reading ||
        t < 1 ||
        t >= 2992 ||
        !s.program.law.iterations;
      $("moveHelp").textContent =
        t < 1
          ? "Advance to the second pose before choosing a move."
          : t >= 2992
            ? "Use a tick before 2992 to leave room for the proposed action."
            : s.reading
              ? "Finish or cancel the pending measurement."
              : !s.program.law.iterations
                ? "Placement needs a positive solver budget."
                : "Compare 25 new grip moves and decide whether to measure before moving.";
      $("timeLabel").textContent = (t * 0.25).toFixed(2) + " s · " + t;
      s.photo = null;
      if (s.photoMode) {
        for (const k of cache.keys())
          if (k < t - 2 || k > t + 5) cache.delete(k);
        for (let k = t; k <= t + 2; k++) loadFrame(k);
        s.photo = cache.get(t)?.image;
      }
      const pending = s.photoMode && !s.photo;
      $("loading").hidden = !pending;
      s.ray = s.doc.trace[method]?.[t] ?? null;
      s.ruler =
        s.plan?.best.tick === t && s.reading
          ? s.plan.best
          : method === "measured" && s.doc.inspection?.tick === t
            ? s.doc.inspection
            : null;
      s.showRef = !s.edited && !!s.doc.observations && $("ref").checked;
      s.synthetic = s.doc.kind === "synthetic";
      s.layout = K.draw($("field"), {
        ...s,
        probe: s.probe?.tick === t && s.instability ? s.probe : null,
        alternative: $("other").checked ? s.alt : null,
      });
      K.timeline($("timeline"), b, t);
      const a = s.selected,
        j = s.selectedNode,
        v = s.path[t][a][j];
      const err = s.showRef
        ? K.dist(v, s.doc.observations[t][a][j]) * 1000
        : null;
      $("cursor").textContent =
        letter[a] +
        j +
        " · " +
        v.map((q) => (q * 1000).toFixed(1)).join(", ") +
        " mm" +
        (err === null ? "" : " · Δ " + err.toFixed(1) + " mm");
      $("separation").textContent =
        p.i === p.j
          ? "The nearest separated segments start at points " +
            p.a +
            " and " +
            p.b +
            ". Gap " +
            p.mm.toFixed(1) +
            " mm. Segments fewer than four edges apart are excluded."
          : letter[p.i] +
            " and " +
            letter[p.j] +
            " are closest now at " +
            p.mm.toFixed(1) +
            " mm in projection. A zero gap can be a crossing at different heights.";
      let details = "";
      if (s.ray) {
        const z = s.ray;
        details =
          "Reading " +
          letter[z.cable] +
          z.node +
          " at tick " +
          t +
          " · " +
          (z.mm === null
            ? "no reliable offset"
            : (z.mm >= 0 ? "+" : "") +
              z.mm.toFixed(1) +
              " mm along the strip") +
          ". Applied from tick " +
          (t + 1) +
          ".";
      } else if (s.edited)
        details =
          "New action. The reference, learned correction and recorded footage are withheld. A simulated grip may be unreachable.";
      else if (s.showGap)
        details =
          "Minimum predicted interior gap at tick " +
          b.launch +
          ". End fixtures and the outer two points of each wire are excluded.";
      else if (s.photoMode)
        details =
          "Frame " +
          t +
          " of the source at 4 Hz. The projected centerlines can miss the wire because camera height, depth and tracking are uncertain.";
      else if (s.hint)
        details =
          "Violet marks the suggested first-frame check. Weights describe competing routes, without a calibration guarantee.";
      else
        details =
          "Drag a grip or use Change action. A solid line is predicted. The thin links show position differences for the selected lead.";
      $("cameraLimit").hidden = s.edited || s.doc.kind !== "camera";
      $("anchorBox").hidden = $("cameraLimit").hidden;
      $("diagnostic").hidden = s.edited || !s.flagged.length;
      if (!$("diagnostic").hidden) {
        const row =
          s.doc.kind === "clip" ? s.doc.capture.notes[t] : s.doc.warning[t];
        const names =
          s.doc.kind === "clip"
            ? row
                .map((why, i) =>
                  why
                    ? (s.doc.capture.mode === "features"
                        ? i
                          ? "end 15"
                          : "end 0"
                        : i
                          ? "blue"
                          : "red") +
                      " (" +
                      why +
                      ")"
                    : "",
                )
                .filter(Boolean)
            : ["Hub", "A", "B", "C", "D"].filter((_, i) => row[i]);
        $("flag").textContent =
          (names.length
            ? "Check " + names.join(", ") + " at this tick. "
            : "") +
          s.flagged.length +
          " of " +
          s.path.length +
          " frames have a tracking warning.";
      }
      if (s.method === "fitted")
        details =
          (t <= 12
            ? "Calibration interval. Showing the default rod. "
            : "After calibration. Using end tags only. ") + details;
      if (s.probe?.tick === t && s.instability)
        details =
          "Inspect point " +
          letter[s.selected] +
          s.probe.node +
          " here. Projected separation " +
          s.probe.gap.toFixed(1) +
          " mm under the supplied motion. Choosing a bend changes a simulation assumption.";
      if (s.ruler)
        details = s.reading
          ? s.photoMode
            ? "Click the cable where it crosses the violet ruler. Skip occluded or ambiguous crossings."
            : "Use Footage to click, or enter the signed offset in millimetres."
          : "Recorded offset " +
            s.ruler.mm.toFixed(1) +
            " mm. " +
            (s.ruler.incompatible
              ? "Outside model support, weights retained."
              : "Weights update at the next tick.");
      $("detail").textContent = details;
    });
  }
  function proposed() {
    const s = state,
      doc = s.doc,
      h = doc.hypotheses,
      k = s.seedId;
    let pose = null;
    if (h) {
      const update = k === "updated";
      const [i, j] = h.query;
      const report = K.fit(h, update ? doc.observations[0][i][j] : null);
      $("hypothesis").textContent =
        h.shapes.length +
        " candidate starts · " +
        report.effective.toFixed(1) +
        " effective by weight. " +
        (update
          ? "Reweighted at " + letter[i] + j + "."
          : "Only the first eight routes are listed.");
      if (k === "average" || update) pose = report.shape;
      else if (k !== "observed") pose = h.shapes[Number(k)];
    }
    return pose;
  }
  function controls() {
    const law = state.doc.program.law;
    const cfg = { ...(state.assumedLaw || {}) };
    if (state.editedFields.has("material")) cfg.law = $("material").value;
    if (state.editedFields.has("memory")) cfg.memory = +$("memory").value;
    if (state.editedFields.has("drag")) cfg.drag = +$("drag").value;
    if (state.editedFields.has("constraint"))
      cfg.hub = cfg.plug = +$("constraint").value;
    $("dragValue").textContent = (cfg.drag ?? law.drag).toFixed(3);
    $("constraintValue").textContent =
      (cfg.hub ?? law.hub) === (cfg.plug ?? law.plug)
        ? String(cfg.plug ?? law.plug)
        : law.hub + " / " + law.plug;
    $("memoryValue").textContent =
      Math.round((cfg.memory ?? law.memory) * 100) + "%";
    for (const key of ["bow", "dx", "dy", "turn"]) {
      const v = +$(key).value;
      $(key + "Value").textContent =
        (v > 0 ? "+" : "") + v + (key === "turn" ? "°" : " mm");
    }
    $("onsetValue").textContent = (0.25 * +$("onset").value).toFixed(2) + " s";
    return {
      shape: proposed(),
      material: cfg,
      cable: state.selected,
      handle: state.handle,
      bends: state.bends,
      dx: +$("dx").value,
      dy: +$("dy").value,
      yaw: +$("turn").value,
      onset: +$("onset").value,
    };
  }
  function refresh() {
    if (editId != null) {
      cancelAnimationFrame(editId);
      editId = null;
    }
    const s = state,
      p = s.doc.program,
      method = $("method").value,
      editable = method === "live";
    const opt = controls();
    s.probe = null;
    const newAction = editable && !!(opt.dx || opt.dy || opt.yaw);
    const y = newAction ? null : s.doc.observations;
    try {
      const q = K.branch(K.displaced(p, opt), s.sides);
      const audit = editable ? K.diagnose(run, q, s.selected) : null;
      const x = s.reading
        ? s.plan.center
        : editable
          ? audit.output
          : s.doc.paths[method];
      const event = (s.instability = audit?.instability);
      const alt =
        method === "measured"
          ? s.doc.paths.weighted
          : event
            ? event.other
            : editable
              ? run({
                  ...q,
                  law: {
                    ...q.law,
                    law: q.law.law === "slider" ? "viscous" : "slider",
                  },
                }).output
              : run(q).output;
      $("buckling").hidden = !editable || (!event && !s.sides[s.selected]);
      $("side").value = String(s.sides[s.selected]);
      $("inspectBend").hidden = !event;
      if (event) {
        const { first, count, check, event: r } = event;
        $("buckleTitle").textContent =
          count === 2 ? "Two possible bends" : "Lower-energy bend";
        $("buckleInfo").textContent =
          "At " +
          (0.25 * first).toFixed(2) +
          " s, a perturbation lowers the incremental cost from " +
          r[0].toFixed(3) +
          " to " +
          Math.min(r[1], r[2]).toFixed(3) +
          ". The imposed grips and starting shape are unchanged.";
        $("witness").textContent =
          "On the supplied movement, check " +
          letter[s.selected] +
          check.node +
          " at " +
          (0.25 * check.tick).toFixed(2) +
          " s. The possibilities differ by " +
          check.gap.toFixed(1) +
          " mm. Left and right face from node 0 to 15. This is a local search, without a force measurement.";
        $("inspectBend").textContent =
          "Jump to " +
          letter[s.selected] +
          check.node +
          " · " +
          (0.25 * check.tick).toFixed(2) +
          " s";
      } else if (s.sides[s.selected]) {
        $("buckleTitle").textContent = "Branch choice saved";
        $("buckleInfo").textContent =
          "No lower-cost perturbation found for this move. Other bends may still be possible.";
        $("witness").textContent = "";
      }
      s.edited = newAction;
      s.path = x;
      s.program = q;
      s.alt = alt;
      s.method = method;
      s.assessment = K.assess(x, y);
      if (!pointer)
        s.extent = K.bounds(x, event ? (y ? [...y, ...alt] : alt) : y || alt);
      s.hint = null;
      if (s.doc.hypotheses && s.tick === 0 && editable) {
        const [a, j] = s.doc.hypotheses.query;
        s.hint = x[0][a][j];
      }
      s.invalid = false;
      say();
    } catch (err) {
      pause();
      s.invalid = true;
      $("moveOpen").disabled = true;
      $("save").disabled = true;
      say(
        "Edit not applied. " +
          err.message +
          " The view retains the last valid forecast.",
      );
      return;
    }
    const b = s.assessment;
    $("save").disabled = false;
    $("error").textContent = y ? b.mm.toFixed(2) + " mm" : "—";
    $("metricLabel").textContent = y ? "Mean error" : "No comparison";
    $("gap").textContent = b.pairs[b.launch].mm.toFixed(1) + " mm";
    $("gap").className = b.pairs[b.launch].mm <= 10 ? "alert" : "";
    $("stretch").textContent = (b.deform[b.peak] * 100).toFixed(1) + "%";
    $("stretch").className = b.deform[b.peak] > 0.15 ? "alert" : "";
    $("worst").textContent = y ? "Largest error" : "Peak strain";
    $("showRef").hidden = !y;
    $("refName").textContent =
      s.doc.kind === "synthetic" ? "Simulated reference" : "Tracked";
    $("showOther").title = s.instability
      ? "Opposing bend or lower-energy solution."
      : editable
        ? "Alternative changes only the contact law."
        : "Compare to the editable physical baseline.";
    $("explanation").textContent =
      explanations[method] +
      (s.instability
        ? " Violet compares a different solve of the same rod."
        : editable
          ? " Alternative switches the contact law."
          : " Editing uses the rod with the displayed start and program turns.");
    $("badge").textContent = newAction
      ? "Simulated move"
      : {
          synthetic: "Synthetic example",
          development: "Development recording",
          recorded: "Recorded motion",
          camera:
            s.doc.split === "development"
              ? "Video · development"
              : "Video reconstruction",
          capture: "User input",
          clip:
            s.doc.capture?.source === "example"
              ? "Practice pattern"
              : "Cable video",
          program: "Simulation program",
        }[s.doc.kind];
    $("badge").className = newAction ? "edited" : "";
    $("status").textContent = newAction
      ? "Only the imposed action and assumed model determine this response."
      : y
        ? "Error covers all " +
          p.start[0].length * 14 +
          " interior points from tick 2. " +
          (b.deform[b.peak] > 0.15
            ? "Over 15% simulated edge strain. Check the geometry."
            : "The first two poses are excluded.")
        : s.doc.kind === "clip"
          ? (s.doc.capture.source === "example"
              ? "Synthetic images. "
              : "Inferred endpoints. ") +
            (b.deform[b.peak] > 0.15
              ? "Over 15% strain. Check the trace or scale."
              : "Top view assumed. Turns fixed at zero. No independent reference.")
          : "The program contains no later interior observations.";
    $("format").querySelector('[value="program"]').disabled = !editable;
    if (!editable && $("format").value === "program")
      $("format").value = "prediction";
    if (newAction && $("format").value === "capture")
      $("format").value = "program";
    $("format").querySelector('[value="capture"]').disabled =
      !s.doc.observations || newAction;
    $("clear").disabled = !newAction;
    $("planReading").disabled = newAction || s.reading;
    if (s.reading) {
      $("format").value = "prediction";
      $("explanation").textContent =
        "Inspect the weighted forecast from the opening calibration. The proposed time uses the full supplied grip path, without later interior readings.";
    }
    for (const [i, btn] of Array.from($("leads").children).entries())
      pressed(btn, i === s.selected);
    chooseVideo(s.photoMode);
  }
  function pause() {
    if (playId != null) cancelAnimationFrame(playId);
    playId = null;
    $("play").textContent = "Play";
  }
  function selectTick(t, allow = false) {
    if (state.reading && t !== state.plan.best.tick) {
      clearPlan();
      refresh();
    }
    state.tick = K.clamp(Math.round(t), 0, state.path.length - 1);
    if (!allow) state.showGap = false;
    const h = state.doc.hypotheses;
    state.hint =
      state.tick === 0 && h && state.method === "live"
        ? state.path[0][h.query[0]][h.query[1]]
        : null;
    paint();
  }
  function advance(now) {
    if (playId == null) return;
    const n = state.path.length;
    const t =
      base + Math.floor((now - started) * 0.004 * Number($("rate").value));
    if (t >= n) {
      selectTick(n - 1);
      pause();
      return;
    }
    if (state.tick !== t) selectTick(t);
    playId = requestAnimationFrame(advance);
  }
  function play() {
    if (playId != null) {
      pause();
      return;
    }
    if (state.invalid) return;
    if (state.reading) {
      clearPlan();
      refresh();
    }
    if (state.tick === state.path.length - 1) selectTick(0);
    base = state.tick;
    started = performance.now();
    $("play").textContent = "Pause";
    playId = requestAnimationFrame(advance);
  }
  function edit(key) {
    pause();
    if (state.reading) clearPlan();
    if (state.method === "fitted" && !state.assumedLaw) {
      const law = (state.assumedLaw = state.doc.identification.ranked[0].law);
      if (key !== "material") $("material").value = law.law;
      if (key !== "drag") $("drag").value = String(law.drag);
      if (key !== "memory") $("memory").value = String(law.memory);
      if (key !== "constraint") $("constraint").value = String(law.plug);
    }
    $("method").value = "live";
    state.editedFields.add(key);
    if (key === "bow") state.bends[state.selected] = +$("bow").value;
    state.showGap = false;
    if (["dx", "dy", "turn", "onset"].includes(key)) {
      state.tick = Math.max(
        state.tick,
        Math.min(state.doc.program.ends.length - 1, +$("onset").value + 7),
      );
    }
    if (editId == null) editId = requestAnimationFrame(refresh);
  }
  function target(event, canvas) {
    const r = canvas.getBoundingClientRect();
    return [event.clientX - r.left, event.clientY - r.top];
  }
  function pick(ev) {
    const layout = state.layout;
    if (!layout || ev.button !== 0) return;
    const p = target(ev, $("field"));
    if (state.reading) {
      if (!state.photoMode || !state.photo || !layout.v.video || !state.ruler) {
        $("readingText").textContent =
          "Return to the suggested time and use Footage to record a point. You can also enter a ruler offset.";
        return;
      }
      try {
        const mm = K.measurement.project(layout.v, state.ruler, p);
        acceptReading(mm, "click");
      } catch (err) {
        $("readingText").textContent = err.message;
      }
      return;
    }
    let low = Infinity,
      pin;
    for (const obj of layout.pins) {
      const d = K.dist(obj.center, p);
      if (d < low) {
        low = d;
        pin = obj.index;
      }
    }
    if (low < 23 && !state.photoMode) {
      pause();
      if (pin !== state.handle) {
        $("dx").value = $("dy").value = $("turn").value = "0";
      }
      state.handle = pin;
      $("handle").value = String(pin);
      const u = layout.v.inverse(p);
      pointer = {
        id: ev.pointerId,
        initial: u,
        back: layout.v.inverse,
        dx: +$("dx").value,
        dy: +$("dy").value,
      };
      $("field").setPointerCapture(ev.pointerId);
      paint();
      return;
    }
    let index = null;
    low = 24;
    layout.points.forEach((wire, c) =>
      wire.forEach((v, j) => {
        const d = K.dist(v, p);
        if (d < low && j > 0 && j < 15) {
          low = d;
          index = [c, j];
        }
      }),
    );
    if (index) {
      pause();
      chooseLead(index[0], index[1]);
    }
  }
  function move(ev) {
    if (!pointer || ev.pointerId !== pointer.id) return;
    const q = pointer.back(target(ev, $("field")));
    const d = K.diff(q, pointer.initial);
    $("dx").value = String(
      K.clamp(Math.round(pointer.dx + 1000 * d[0]), -120, 120),
    );
    $("dy").value = String(
      K.clamp(Math.round(pointer.dy + 1000 * d[1]), -120, 120),
    );
    edit("dx");
  }
  function release(ev) {
    if (pointer && ev.pointerId === pointer.id) {
      pointer = null;
      refresh();
    }
  }
  function chooseLead(i, j = 8) {
    const s = state;
    if (i >= s.bends.length) return;
    $("bow").value = String(s.bends[i]);
    s.selected = i;
    s.selectedNode = j;
    refresh();
  }
  function projectData(s) {
    const settings = {
      method: s.method,
      program: s.program,
      geometry: s.seedId,
      sides: s.sides,
      handle: s.handle,
      cable: s.selected,
      point: s.selectedNode,
      tick: s.tick,
      bends: s.bends,
      dx: +$("dx").value,
      dy: +$("dy").value,
      yaw: +$("turn").value,
      onset: +$("onset").value,
      photo: s.photoMode,
      other: $("other").checked,
      reference: $("ref").checked,
    };
    K.projects.applied(s.doc, settings);
    return {
      format: K.projects.format,
      source: s.doc,
      frames: s.frames,
      settings,
    };
  }
  function restoreProject(file) {
    const { doc, frames, settings: m } = K.projects.read(file);
    // Validate the edited solve before replacing a user's active document.
    run(m.program);
    load(doc, frames);
    const s = state;
    s.selected = m.cable;
    s.selectedNode = m.point;
    s.tick = m.tick;
    s.sides = m.sides.slice();
    s.seedId = m.geometry;
    s.handle = m.handle;
    s.bends = m.bends.slice();
    s.assumedLaw = m.program.law;
    s.photoMode = m.photo && frames.length > 0;
    $("ref").checked = m.reference;
    $("other").checked = m.other;
    for (const [name, value] of Object.entries({
      method: m.method,
      route: s.seedId,
      handle: s.handle,
      bow: m.bends[m.cable],
      dx: m.dx,
      dy: m.dy,
      turn: m.yaw,
      onset: m.onset,
      material: s.assumedLaw.law,
      drag: s.assumedLaw.drag,
      memory: s.assumedLaw.memory,
      constraint: s.assumedLaw.plug,
    }))
      $(name).value = String(value);
    $("format").value = "project";
    refresh();
  }
  function exportFile() {
    const s = state,
      key = $("format").value;
    if (s.invalid) return;
    let value, name;
    if (key === "project") {
      try {
        K.check(!s.reading, "Finish or cancel the pending reading first.");
        value = JSON.stringify(projectData(s));
        K.check(
          value.length < 245000000,
          "This project is too large. Export a session and the original movie separately.",
        );
        name = "experiment.private.json";
      } catch (error) {
        say(error.message);
        return;
      }
    } else if (key === "program") {
      if (s.method !== "live") return;
      value = JSON.stringify(s.program);
      name = "program.planar.json";
    } else if (key === "prediction") {
      value = K.csv(s.path);
      name = s.method + ".forecast.csv";
    } else if (key === "session") {
      value = JSON.stringify(s.doc);
      name = "table.session.json";
    } else if (key === "capture" && s.doc.observations && !s.edited) {
      // Reference grips may differ from inferred ones. Never mix
      // their coordinates with the five camera-based turn estimates.
      value = K.csv(
        s.doc.observations,
        s.doc.kind === "camera" ? null : s.doc.program.turns,
      );
      name = "capture.csv";
    } else return;
    const link = document.createElement("a"),
      url = URL.createObjectURL(
        new Blob([value], {
          type: name.endsWith("csv") ? "text/csv" : "application/json",
        }),
      );
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function controlsReading(s) {
    $("readingForm").hidden = !s.reading;
    const r = s.doc.inspection;
    $("clearReading").hidden = !r || s.reading;
    $("jumpImpact").hidden = !r || s.reading || r.incompatible;
    $("planReading").textContent = r
      ? "Replace reading"
      : "Find one useful reading";
    $("planReading").disabled = !!s.edited || !!s.reading;
    const label = $("readingText");
    if (!r)
      label.textContent =
        "Choose one time and point using the full supplied grip path and the spread of possible responses.";
    else {
      label.textContent =
        "Measured " +
        r.mm.toFixed(1) +
        " mm at " +
        (r.tick * 0.25).toFixed(2) +
        " s. " +
        (r.incompatible
          ? "All models miss by at least " +
            r.nearest.toFixed(1) +
            " mm. Weights unchanged. Check scale, hidden contacts and the trace."
          : "Changed " +
            r.maximum.mm.toFixed(1) +
            " mm at most. " +
            r.effective.toFixed(1) +
            " effective models remain.");
    }
  }
  function clearPlan() {
    state.reading = false;
    state.plan = null;
    controlsReading(state);
  }
  function discover() {
    const s = state;
    if (!s.doc.identification || s.edited) return;
    pause();
    try {
      const { program, identification, capture } = s.doc;
      const plan = K.measurement.plan(
        program,
        identification,
        capture.ppm,
        run,
      );
      const b = plan.best;
      s.plan = plan;
      s.reading = true;
      s.assumedLaw = null;
      values();
      s.selectedNode = b.node;
      s.tick = b.tick;
      s.photoMode = !!s.frames.length;
      $("method").value = "fitted";
      $("other").checked = false;
      $("observedOffset").value = "";
      controlsReading(s);
      $("readingText").textContent =
        "At " +
        (b.tick * 0.25).toFixed(2) +
        " s check A" +
        b.node +
        ". Using the full grip path and " +
        plan.sigma.toFixed(1) +
        " mm noise, estimated model spread falls from " +
        plan.rms.toFixed(1) +
        " to " +
        plan.expected.toFixed(1) +
        " mm RMS. This estimate is not a guarantee.";
      refresh();
    } catch (e) {
      clearPlan();
      $("readingText").textContent = e.message;
    }
  }
  function acceptReading(mm, origin) {
    const s = state;
    if (!s.reading || !s.plan) return;
    K.check(
      Number.isFinite(mm) && Math.abs(mm) <= K.rulerLimit,
      "Use an offset within " + K.rulerLimit + " mm of the ruler center.",
    );
    const q = K.measurement.update(s.plan, mm);
    const doc = K.session({
      ...s.doc,
      inspection: { ...q.info, origin },
      paths: { ...s.doc.paths, weighted: s.plan.center, measured: q.response },
    });
    s.doc = doc;
    clearPlan();
    populate(s);
    $("method").value = "measured";
    $("other").checked = true;
    $("format").value = "prediction";
    if (!q.info.incompatible) {
      s.tick = q.info.maximum.tick;
      s.selectedNode = q.info.maximum.node;
    } else s.tick = q.info.tick;
    refresh();
  }
  function removeReading() {
    if (!state.doc.inspection) return;
    pause();
    const { inspection, paths, ...doc } = state.doc;
    const { weighted, measured, ...other } = paths;
    state.doc = K.session({ ...doc, paths: other });
    populate(state);
    reset();
  }
  function alignHub(source) {
    pause();
    try {
      const xy = ["hubX", "hubY"].map((id) => $(id).value.trim());
      K.check(
        source !== "manual" || xy.every((v) => v !== "" && Number.isFinite(+v)),
        "Enter both initial hub coordinates.",
      );
      K.check(
        !state.invalid && !state.edited,
        "Clear the new move or invalid edit before changing the origin.",
      );
      const next = K.projects.alignProject(
        projectData(state),
        xy.map((v) => +v / 1000),
        source,
      );
      restoreProject(next);
      $("anchorBox").open = true;
    } catch (err) {
      $("hubReport").textContent = err.message;
    }
  }
  function handlers() {
    $("applyHub").onclick = () => alignHub("manual");
    $("useHub").onclick = () => alignHub("tracker");
    $("undoHub").onclick = () => alignHub("undo");
    root.RF_CHOICE.dialog.bind({
      current: () => state,
      pause,
      preview(program, parent, last) {
        // Store the first interactive session in memory until the user
        // explicitly opens another recording or returns to it.
        const backup = previous ?? projectData(parent);
        const doc = K.session(program);
        doc.title = "Placement preview";
        load(doc);
        previous = backup;
        $("returnBar").hidden = false;
        selectTick(last);
      },
      save(packet) {
        const a = document.createElement("a");
        const url = URL.createObjectURL(
          new Blob([JSON.stringify(packet)], { type: "application/json" }),
        );
        a.download = "placement.private.json";
        a.href = url;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      },
    });
    $("moveBack").onclick = () => {
      if (previous) restoreProject(previous);
    };
    root.RF_VIDEO.bind({ load, run, pause });
    $("planReading").onclick = discover;
    $("applyReading").onclick = () => {
      try {
        const s = $("observedOffset").value.trim();
        K.check(s !== "", "Enter a signed offset or click the crossing.");
        acceptReading(Number(s), "entered");
      } catch (err) {
        $("readingText").textContent = err.message;
      }
    };
    $("clearReading").onclick = removeReading;
    $("cancelReading").onclick = () => {
      clearPlan();
      refresh();
    };
    $("jumpImpact").onclick = () => {
      const r = state.doc.inspection;
      if (!r) return;
      pause();
      state.assumedLaw = null;
      values();
      $("method").value = "measured";
      $("other").checked = true;
      state.selectedNode = r.maximum.node;
      state.tick = r.maximum.tick;
      refresh();
    };
    $("squeeze").onclick = () => load(K.compression());
    $("side").onchange = () => {
      state.sides[state.selected] = +$("side").value;
      $("other").checked = true;
      edit("side");
    };
    $("inspectBend").onclick = () => {
      pause();
      if (!state.instability) return;
      const { check } = state.instability;
      state.selectedNode = check.node;
      $("other").checked = true;
      selectTick(check.tick);
      state.probe = check;
      paint();
    };
    $("useProfile").onclick = () => {
      const q = state.doc.identification?.ranked[+$("profile").value];
      if (!q) return;
      for (const key of ["drag", "constraint", "memory", "material"])
        state.editedFields.delete(key);
      const law = (state.assumedLaw = q.law);
      $("material").value = law.law;
      $("drag").value = String(law.drag);
      $("memory").value = String(law.memory);
      $("constraint").value = String(law.plug);
      $("format").value = "program";
      edit("assumption");
    };
    $("play").onclick = play;
    $("reset").onclick = reset;
    $("seek").oninput = () => {
      pause();
      selectTick(+$("seek").value);
    };
    $("rate").onchange = () => {
      if (playId != null) {
        pause();
        play();
      }
    };
    $("timeline").onclick = (e) => {
      pause();
      selectTick(
        (target(e, $("timeline"))[0] / $("timeline").clientWidth) *
          (state.path.length - 1),
      );
    };
    $("ref").onchange = $("other").onchange = paint;
    $("method").onchange = () => {
      pause();
      clearPlan();
      state.assumedLaw = null;
      values();
      selectSeed();
      state.showGap = false;
      refresh();
    };
    $("route").onchange = () => {
      state.seedId = $("route").value;
      edit("route");
    };
    $("measure").onclick = () => {
      const h = state.doc.hypotheses;
      if (!h || !state.doc.observations) return;
      const [c, j] = h.query;
      state.tick = 0;
      state.selected = c;
      $("bow").value = String(state.bends[c]);
      state.selectedNode = j;
      $("route").value = "updated";
      state.seedId = "updated";
      edit("route");
    };
    $("material").onchange = () => edit("material");
    $("handle").onchange = () => {
      state.handle = +$("handle").value;
      edit("handle");
    };
    for (const name of all) $(name).oninput = () => edit(name);
    $("clear").onclick = () => {
      $("dx").value = $("dy").value = $("turn").value = "0";
      edit("clear");
    };
    $("worst").onclick = () => {
      pause();
      selectTick(
        state.assessment.mm === null
          ? state.assessment.peak
          : state.assessment.worst,
      );
    };
    $("jumpFlag").onclick = () => {
      pause();
      if (state.flagged.length)
        selectTick(
          state.flagged.find((t) => t > state.tick) ?? state.flagged[0],
        );
    };
    $("closest").onclick = () => {
      pause();
      state.showGap = true;
      selectTick(state.assessment.launch, true);
    };
    Array.from($("leads").children).forEach((el, i) => {
      el.onclick = () => chooseLead(i);
    });
    $("grid").onclick = () => chooseVideo(false);
    $("video").onclick = () => chooseVideo(true);
    $("field").onpointerdown = pick;
    $("field").onpointermove = move;
    $("field").onpointerup =
      $("field").onpointercancel =
      $("field").onlostpointercapture =
        release;
    $("save").onclick = exportFile;
    $("format").onchange = () => {
      if (!state.invalid)
        say(
          $("format").value === "project"
            ? "A full project includes measurements and any source frames. Keep the download private."
            : "",
        );
    };
    $("open").onclick = () => $("input").click();
    $("input").onchange = async () => {
      const file = $("input").files[0];
      if (!file) return;
      try {
        K.check(
          file.size < 250000000,
          "Please load a file smaller than 250 MB.",
        );
        const text = await file.text();
        const parsed = file.name.toLowerCase().endsWith(".csv")
          ? K.fromCSV(text)
          : JSON.parse(text);
        if (parsed.format === K.projects.format) restoreProject(parsed);
        else load(parsed);
      } catch (e) {
        say(e.message);
      }
      $("input").value = "";
    };
    $("restore").onclick = () => load(root.RF_TABLE_DATA, root.RF_TABLE_FRAMES);
    document.addEventListener("keydown", (e) => {
      if ($("captureDialog").open || $("moveDialog").open) return;
      if (
        e.target.tagName === "INPUT" ||
        e.target.tagName === "SELECT" ||
        e.target.tagName === "BUTTON" ||
        e.target.tagName === "SUMMARY"
      )
        return;
      if (![" ", "ArrowLeft", "ArrowRight"].includes(e.key)) return;
      e.preventDefault();
      if (e.key === " ") play();
      else {
        pause();
        selectTick(state.tick + (e.key === "ArrowRight" ? 1 : -1));
      }
    });
    new ResizeObserver(paint).observe($("scene"));
  }
  try {
    run = K.engine(
      Uint8Array.from(atob(root.RF_BUCKLE_WASM), (v) => v.charCodeAt(0)),
    );
    handlers();
    load(root.RF_TABLE_DATA, root.RF_TABLE_FRAMES);
  } catch (e) {
    say("Unable to start the table. " + e.message);
  }
})(globalThis);
