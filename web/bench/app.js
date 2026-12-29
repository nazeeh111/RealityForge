(function () {
  "use strict";
  const F = globalThis.RF_B,
    d = globalThis.RF_BENCH,
    $ = (id) => document.getElementById(id);
  const sim = d.label === "Synthetic example",
    personal = d.label === "Imported bench trial";
  const names = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"];
  const plans = {
    uniform: "16 spread evenly",
    first: "First 16",
    active: "16 selected by model",
    random: "16 random times",
    grid: "16 random on grid",
    start: "First two",
    dense: "All 1,000",
  };
  const notes = {
    phase:
      "Uses two starting angles to align earlier runs. It only works for a repeated program.",
    bank: "Keeps five elastic sliders and both directions of engagement available. The gains are learned.",
    choose:
      "Selects a law for each channel using validation data on the four earlier runs.",
    fixed:
      "Each channel uses one fitted sliding threshold and a velocity term.",
  };
  const c = {
    law: "phase",
    plan: "uniform",
    gain: 1,
    extras: [],
    t: 3100,
    axis: 2,
    zoom: false,
  };
  const channels = Array.from($("channels").children);
  let state = null,
    last = null,
    proposal = null,
    seekAt = null,
    playing = false;
  let timer = 0,
    frameRequest = 0;
  const fmt = (v) => v.toFixed(c.axis < 3 ? 1 : 3);
  const unit = () => (c.axis < 3 ? "mN" : "mN·m");
  const time = (t) => (t * d.dt).toFixed(2) + " s";
  function number(id, value, units) {
    const small = document.createElement("small");
    small.textContent = " " + units;
    $(id).textContent = value;
    $(id).append(small);
  }
  function planMenu() {
    for (const [key, title] of Object.entries(plans)) {
      if (!d.schedules[key]) continue;
      const option = document.createElement("option");
      option.value = key;
      option.textContent = title;
      $("plan").append(option);
    }
    $("source").textContent =
      (sim ? d.label : personal ? d.label : "CD-CJME · " + d.label) +
      "   /   " +
      d.grams +
      " g   /   50 Hz";
    $("origin").textContent = sim
      ? "All signals in this example are simulated. They have no independent physical validation."
      : personal
        ? "This file contains a user-supplied capture and derived fits. Sensor alignment, units and specimen identity require an independent check."
        : "This file contains a CD-CJME recording, a nominal angle program and fitted data from previous periods. The original apparatus uses one cable-driven joint. All nominal angles repeat up to a cyclic shift. Simulated edits have no measured ground truth.";
  }
  function update(reason = "") {
    $("notice").textContent = "";
    try {
      state = F.run(d, c);
    } catch (error) {
      if (last) Object.assign(c, last, { extras: [...last.extras] });
      $("notice").textContent = error.message;
      controls();
      return;
    }
    last = { ...c, extras: [...c.extras] };
    controls();
    const edited = c.gain !== 1;
    number("force", edited ? "—" : state.error[0].toFixed(2), "mN");
    number("moment", edited ? "—" : state.error[1].toFixed(3), "mN·m");
    $("status").textContent = edited
      ? "Edited drive · Simulated response only. No matching observation or score."
      : reason ||
        (sim
          ? "Synthetic comparison"
          : c.extras.length
            ? "Exploratory refit"
            : "Recorded program") +
          " · Mean vector errors from 20 to 100 seconds.";
    $("planNote").textContent =
      state.model.indices.length +
      " six-axis readings in the first 20 s. The response is then predicted without sensor feedback.";
    $("actionNote").textContent = edited
      ? "Applied after 20 s with a one-second ramp. New angles are unvalidated."
      : c.law === "phase"
        ? "A change switches to the fixed bank. Phase replay cannot predict a new action."
        : "Adjust the command after 20 s. A changed program has no matching recording.";
    request();
  }
  function controls() {
    $("angle").value = c.gain * 100;
    $("gain").textContent = Math.round(c.gain * 100) + "%";
    $("law").value = c.law;
    $("plan").value = c.plan;
    $("lawNote").textContent = notes[c.law];
    $("world").disabled = c.law === "phase";
    if ($("world").disabled && $("format").value === "world")
      $("format").value = "forecast";
    $("undo").disabled = !c.extras.length;
    channels.forEach((b, i) =>
      b.setAttribute("aria-pressed", String(i === c.axis)),
    );
    $("zoom").textContent = c.zoom ? "Full period" : "Zoom to 10 s";
    $("zoom").setAttribute("aria-pressed", String(c.zoom));
  }
  function request() {
    if (!frameRequest)
      frameRequest = requestAnimationFrame(() => {
        frameRequest = 0;
        render();
      });
  }
  function pair(p) {
    const [a, b, g, h, d0] = F.mix(state.model, p)[c.axis],
      group = state.model.group;
    return (i) =>
      i < d.cutoff
        ? null
        : 1000 *
          (d0 +
            a * group[0][i][c.axis] +
            b * group[1][i][c.axis] +
            g * group[2][i][c.axis] +
            h * group[3][i][c.axis]);
  }
  function render() {
    if (!state) return;
    const { t, axis } = c,
      model = state.model,
      observed = c.gain === 1;
    const show = $("alternatives").checked;
    const q = F.alternatives(model, t, axis, 1);
    const pred = (i) => (i < d.cutoff ? null : 1000 * state.hat[i][axis]);
    const truth = observed ? (i) => 1000 * d.observed[i][axis] : null;
    const value = (x) => fmt(x) + " " + unit();
    $("actual").hidden = !observed;
    $("actual").textContent = observed
      ? (sim ? "Reference " : "Measured ") + value(truth(t))
      : "";
    $("current").textContent = "Fit " + value(pred(t));
    $("band").hidden = !show;
    $("band").textContent = "At cursor ±" + value(q.width * 1000);
    $("seek").value = t;
    $("seek").setAttribute("aria-valuetext", time(t));
    $("time").textContent = time(t);
    $("summary").textContent =
      names[axis] +
      " at " +
      time(t) +
      " · " +
      (truth
        ? "Absolute error " + value(Math.abs(truth(t) - pred(t)))
        : "Simulated") +
      (show
        ? " · Two fits with one extra loss unit. No coverage guarantee."
        : "");
    const canvas = $("plot"),
      w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    const scale = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * scale))
      canvas.width = Math.round(w * scale);
    if (canvas.height !== Math.round(h * scale))
      canvas.height = Math.round(h * scale);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    if (!playing) {
      proposal = c.extras.length < 8 ? F.advise(model, t, axis) : null;
      $("reveal").disabled = !proposal;
      $("proposal").textContent = proposal
        ? "Read all six channels at " +
          time(proposal.tick) +
          " to narrow the " +
          names[axis] +
          " fit range at " +
          time(t) +
          " by " +
          ((1 - proposal.ratio) * 100).toFixed(1) +
          "%. Uses the original calibration window. Actual error can grow."
        : c.extras.length >= 8
          ? "Eight extra readings added. Undo one or choose another calibration schedule."
          : "All candidate times have been observed. Try a smaller schedule.";
    } else {
      proposal = null;
      $("reveal").disabled = true;
      $("proposal").textContent =
        "Pause at a target time to compare additional readings.";
    }
    seekAt = globalThis.RF_draw(ctx, w, h, {
      cut: d.cutoff,
      count: d.angle.length,
      dt: d.dt,
      t,
      zoom: c.zoom,
      angle: state.angle,
      unit: unit(),
      pred,
      truth,
      other: show ? [pair(q.lo), pair(q.hi)] : null,
      picked: model.indices,
      next: proposal?.tick,
    });
  }
  function stop() {
    playing = false;
    if (timer) cancelAnimationFrame(timer);
    timer = 0;
    $("play").textContent = "Play";
  }
  function play() {
    if (playing) {
      stop();
      request();
      return;
    }
    if (c.t >= 4999) c.t = d.cutoff;
    playing = true;
    $("play").textContent = "Pause";
    let before = performance.now(),
      carry = 0;
    function advance(now) {
      if (!playing) return;
      carry += ((now - before) * Number($("speed").value)) / 20;
      before = now;
      const step = Math.floor(carry);
      carry -= step;
      if (step > 0) {
        c.t = Math.min(c.t + step, 4999);
        if (c.t === 4999) stop();
        request();
      }
      if (playing) timer = requestAnimationFrame(advance);
    }
    timer = requestAnimationFrame(advance);
  }
  function seek(t) {
    stop();
    c.t = t;
    request();
  }
  function restart() {
    stop();
    c.extras = [];
    update();
  }
  function output() {
    let name = "angles.csv",
      mime = "text/csv",
      data;
    if ($("format").value === "world") {
      const obj = F.compile(d.laws, c.law, state.model);
      data = JSON.stringify(obj);
      name = "joint.response.json";
      mime = "application/json";
    } else if ($("format").value === "angle") {
      data = "angle_deg\n" + state.angle.join("\n") + "\n";
    } else {
      data = "tick,angle_deg,fx_N,fy_N,fz_N,mx_Nm,my_Nm,mz_Nm\n";
      for (let i = d.cutoff; i < state.hat.length; i++)
        data += [i, state.angle[i], ...state.hat[i]].join(",") + "\n";
      name = c.gain === 1 ? "response.csv" : "simulated-response.csv";
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([data], { type: mime }));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }
  planMenu();
  channels.forEach((b, i) => {
    b.onclick = () => {
      c.axis = i;
      controls();
      request();
    };
  });
  $("play").onclick = play;
  $("zoom").onclick = () => {
    c.zoom = !c.zoom;
    controls();
    request();
  };
  $("seek").oninput = () => seek(Number($("seek").value));
  $("alternatives").onchange = request;
  $("law").onchange = () => {
    c.law = $("law").value;
    if (c.law === "phase") c.gain = 1;
    restart();
  };
  $("plan").onchange = () => {
    c.plan = $("plan").value;
    restart();
  };
  $("angle").oninput = () => {
    stop();
    c.gain = Number($("angle").value) / 100;
    if (c.gain !== 1 && c.law === "phase") {
      c.law = "bank";
      c.extras = [];
    }
    update();
  };
  $("reset").onclick = () => {
    c.gain = 1;
    c.law = "phase";
    c.plan = "uniform";
    c.zoom = false;
    c.axis = 2;
    c.t = 3100;
    restart();
  };
  $("reveal").onclick = () => {
    if (!proposal || playing) return;
    const prev = state.error;
    c.extras.push(proposal.tick);
    update();
    proposal = null;
    $("reveal").disabled = true;
    if (prev && state.error)
      $("status").textContent =
        "Exploratory refit · Force error changed from " +
        prev[0].toFixed(2) +
        " to " +
        state.error[0].toFixed(2) +
        " mN.";
  };
  $("undo").onclick = () => {
    c.extras.pop();
    update();
  };
  $("save").onclick = output;
  $("plot").onpointerdown = (e) => {
    if (seekAt)
      seek(seekAt(e.clientX - e.currentTarget.getBoundingClientRect().left));
  };
  document.addEventListener("keydown", (e) => {
    if (
      e.key === " " &&
      !e.repeat &&
      !["BUTTON", "INPUT", "SELECT", "SUMMARY"].includes(e.target.tagName)
    ) {
      e.preventDefault();
      play();
    }
  });
  new ResizeObserver(request).observe($("plot"));
  update();
})();
