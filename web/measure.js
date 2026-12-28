// Scheduling is deliberately separate from scoring. The recorder can be
// absent without changing the chosen frame or the error-free forecast.
(function (F) {
  "use strict";
  const { check, add, sub, mul, norm } = F;
  function referenceMarker(t) {
    const a = t.chains;
    return a.length > 1 ? a.at(-1).at(-1) : a[0][Math.floor(a[0].length / 2)];
  }
  function minimum(array, k) {
    let j = k;
    for (let i = k + 1; i < array.length; i++) if (array[i] < array[j]) j = i;
    return j;
  }
  function lowest(points, free) {
    let z = Infinity,
      index = 2;
    for (let j = 2; j < points.length; j++)
      for (const id of free) {
        if (points[j][id][2] < z) {
          z = points[j][id][2];
          index = j;
        }
      }
    return { z, index };
  }
  function schedule(t, x, marker = referenceMarker(t)) {
    check(
      t.driver.every((row) => row.every((d, i) => d[0] === t.driver[0][i][0])),
      "Use a fixed grip set for camera scheduling.",
    );
    const free = t.driver[0].flatMap((d, i) => (d[0] ? [] : [i]));
    check(free.includes(marker), "Pick a free marker to schedule a camera.");
    const chord = sub(t.start[1][t.frame[1]], t.start[1][t.frame[0]]);
    const offset = mul(
      [-chord[1], chord[0], 0],
      0.1 / Math.max(Math.hypot(chord[0], chord[1]), 1e-9),
    );
    const goal = add(t.start[1][marker], add(offset, [0, 0, -0.04]));
    const from = Math.min(
      t.driver.length - 1,
      Math.max(2, Math.round(0.5 / t.dt)),
    );
    const distance = x.map((p) => norm(sub(p[marker], goal)));
    const index = minimum(distance, from);
    const first = distance.findIndex((v, i) => i >= from && v <= 0.07);
    const online = first < 0 ? distance.length - 1 : first;
    const height = Math.min(...free.map((i) => t.start[1][i][2])) - 0.05;
    const worst = lowest(x, free);
    return {
      marker,
      goal,
      index,
      online,
      from,
      free,
      height,
      frameLow: worst.index,
      clearance_mm: (worst.z - height) * 1000,
      predicted_mm: distance[index] * 1000,
      time_s: index * t.dt,
      online_s: online * t.dt,
      threshold_reached: first >= 0,
    };
  }
  function grade(plan, observations) {
    const { goal, marker, index, online, from, free, height } = plan;
    const d = observations.map((p) => 1000 * norm(sub(p[marker], goal)));
    const best = minimum(d, from);
    return {
      best,
      oracle_mm: d[best],
      selected_mm: d[index],
      trigger_mm: d[index] - d[best],
      online_mm: d[online] - d[best],
      clearance_mm: 1000 * (lowest(observations, free).z - height),
    };
  }

  // A repeat can revise weights only when it matches the proposed reset and
  // action through the sample. Tolerances are acceptance screens, not priors.
  function reading(capture, trial, probe) {
    const { frame, axis, th, mark } = probe;
    check(
      capture.format === "realityforge.capture/1",
      "Choose a converted follow-up capture.",
    );
    const q = F.fromCapture(capture).trial;
    check(
      JSON.stringify(q.chains) === JSON.stringify(trial.chains) &&
        Math.abs(q.dt - trial.dt) < 1e-7,
      "Use the same tree, axes and sample period.",
    );
    check(
      q.driver.length > frame,
      "The recording stops before the proposed reading.",
    );
    let start = 0,
      grip = 0;
    for (let k = 0; k < 2; k++)
      for (let i = 0; i < trial.start[0].length; i++) {
        start = Math.max(start, norm(sub(q.start[k][i], trial.start[k][i])));
      }
    for (let f = 0; f <= frame; f++)
      for (let i = 0; i < q.driver[f].length; i++) {
        const a = q.driver[f][i],
          b = trial.driver[f][i];
        check(a[0] === b[0], "Different grip layout. Reconstruct the model.");
        if (a[0]) grip = Math.max(grip, norm(sub(a.slice(1), b.slice(1))));
      }
    check(
      start <= 0.006 && grip <= 0.003,
      "Reset or grip path differs from the probe. Reconstruct with this trial instead.",
    );
    const mm = capture.xyz[frame][mark][axis] * 1000;
    check(
      probe.read.some((v) => Math.abs(mm - v) <= 6 + 1e-8),
      "All models miss this readout by over 6 mm. Add the trial to calibration instead.",
    );
    return {
      above: mm > th,
      measurement_mm: mm,
      max_start_mm: start * 1000,
      max_grip_mm: grip * 1000,
    };
  }
  function assimilate(weights, probe, event) {
    const likelihood = probe.p.map((v) => (event.above ? v : 1 - v));
    return {
      weights: F.update(weights, likelihood),
      receipt: {
        ...event,
        marker: probe.mark,
        axis: "xyz"[probe.axis],
        frame: probe.frame,
        threshold_mm: probe.th,
        action: probe.action.title,
        prior: [...weights],
        likelihood,
      },
    };
  }
  Object.assign(F, { referenceMarker, schedule, grade, reading, assimilate });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
