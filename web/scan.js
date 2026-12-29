// Replay a numeric conditional response filter. The prediction routine
// receives addressed XYZ packets only, never an array of target positions.
(function (F) {
  "use strict";
  const { add, sub, mul, norm, check, indices, basis, local, world } = F;
  function checkScan(d) {
    if (d.scan.sensor_sd_mm !== undefined)
      check(
        Number.isFinite(d.scan.sensor_sd_mm) &&
          d.scan.sensor_sd_mm >= 0 &&
          d.scan.sensor_sd_mm <= 100,
        "Use a sensor standard deviation between 0 and 100 mm per axis.",
      );
    const t = d.trial,
      n = t.start[0].length,
      m = d.scan,
      w = d.world;
    const [trunk, ...arms] = t.chains,
      target = [...trunk.slice(0, 2), ...trunk.slice(-2)];
    const sites = [
      ...[1, 2, 3].map((j) => trunk[Math.floor((j * trunk.length) / 4)]),
      ...arms.map((p) => p[Math.floor(p.length / 2)]),
    ];
    const k = sites.length;
    const scored = indices(n, (i) => i).filter(
      (i) => !target.includes(i) && !sites.includes(i),
    );
    const equals = (v, b) =>
      Array.isArray(v) &&
      v.length === b.length &&
      v.every((x, j) => x === b[j]);
    check(
      !d.monitor &&
        !d.shape_goal &&
        w.correction &&
        !w.drift &&
        Math.abs(t.dt - 0.01) < 1e-8 &&
        t.driver.length >= 50 &&
        t.driver.length <= 1200 &&
        t.observed.every((p) => p.every(Boolean)) &&
        t.driver.every((p) =>
          p.every((a, i) => a[0] === Number(target.includes(i))),
        ) &&
        equals(t.frame, [trunk[0], trunk.at(-1)]) &&
        trunk.length >= 10 &&
        n <= 36 &&
        k <= 6 &&
        arms.every((p) => p.length >= 3 && trunk.includes(p[0])) &&
        new Set(sites).size === k &&
        sites.every((v) => !target.includes(v)) &&
        equals(m.sites, sites) &&
        equals(m.score_ids, scored) &&
        m.delay === 1,
      "Expected the original grip layout and the complete off-sensor mask.",
    );
    check(
      Array.isArray(m.coef) &&
        m.coef.length === k &&
        m.coef.every(
          (a) =>
            Array.isArray(a) &&
            a.length === 12 * k &&
            a.every(
              (v) =>
                Array.isArray(v) &&
                v.length === 3 * n &&
                v.every((x) => Number.isFinite(x) && Math.abs(x) <= 1000),
            ),
        ),
      "Invalid phase coefficients.",
    );
    if (d.stream)
      check(
        (!d.observation || d.source?.separate_sensor === true) &&
          Array.isArray(d.stream) &&
          d.stream.length === t.driver.length - 3 &&
          d.stream.every(
            (row) =>
              Array.isArray(row) &&
              row.length === 3 &&
              row.every((x) => Number.isFinite(x) && Math.abs(x) <= 100),
          ),
        "Use an addressed log in metres. Combined evidence requires a separately identified sensor.",
      );
  }

  function scanLog(d, source) {
    checkScan(d);
    check(
      !d.observation,
      "Open a sensor program without a full reference first.",
    );
    const rows = source
      .replace(/^\ufeff/, "")
      .trim()
      .split(/\r?\n/);
    check(
      rows.shift() === "frame,id,x,y,z" &&
        rows.length === d.trial.driver.length - 3,
      "Use the program's exact CSV schedule with a reading for each row.",
    );
    const ids = d.scan.sites;
    return rows.map((row, j) => {
      const [tick, id, ...v] = row.split(",").map((x) => x.trim());
      check(
        tick === String(j + 2) &&
          id === String(ids[j % ids.length]) &&
          v.length === 3 &&
          v.every(
            (x) =>
              /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(x) &&
              Number.isFinite(+x) &&
              Math.abs(+x) <= 100,
          ),
        "Invalid address, time or XYZ reading at frame " +
          (j + 2) +
          ". Use metres.",
      );
      return v.map(Number);
    });
  }
  function scanPackets(d) {
    if (d.stream) return d.stream;
    const m = d.scan;
    check(d.observation, "Attach a complete comparison to extract readings.");
    return indices(
      d.trial.driver.length - 3,
      (j) => d.observation[j + 2][m.sites[j % m.sites.length]],
    );
  }

  function scanCSV(d, coordinates) {
    const sites = d.scan.sites,
      k = sites.length;
    const packets = coordinates ? scanPackets(d) : null;
    const lines = indices(d.trial.driver.length - 3, (j) =>
      [j + 2, sites[j % k], ...(packets ? packets[j] : ["", "", ""])].join(","),
    );
    return "frame,id,x,y,z\n" + lines.join("\n") + "\n";
  }

  function scanProgram(d) {
    checkScan(d);
    const { format, units, up, trial, world, scan } = d;
    return {
      format,
      units,
      up,
      trial,
      world,
      scan,
      label: "Rotating sensor",
      source: {
        kind: "scan",
        label: "Boundary program",
        calibration_count: 8,
        note: "The separate sensor log supplies one XYZ sample per frame. The log is needed for conditional replay.",
      },
    };
  }

  function scanEstimate(t, filter, rest, base, packets) {
    const n = t.start[1].length,
      sites = filter.sites,
      k = sites.length,
      steps = t.driver.length;
    check(
      packets.length === steps - 3 &&
        packets.every(
          (p) =>
            Array.isArray(p) &&
            p.length === 3 &&
            p.every((x) => Number.isFinite(x) && Math.abs(x) <= 100),
        ),
      "Supply only the one-channel observations through the penultimate frame.",
    );
    const [a, b] = t.frame;
    const axes = t.driver.map((p) => basis(sub(p[b].slice(1), p[a].slice(1))));
    const values = packets.map((p, j) =>
      local(sub(p, base[j + 2][sites[j % k]]), axes[j + 2]),
    );
    const zero = [0, 0, 0];
    const points = base.map((pose, f) => {
      if (f < 2) return pose.map((v) => v.slice());
      const range = (lag) =>
        indices(k, (i) => values[f - 3 - i - lag * k] || zero).flat();
      const [u, v, w, x] = [0, 1, 3, 8].map(range);
      const z = [...u, ...sub(u, v), ...sub(v, w), ...sub(w, x)];
      const c = filter.coef[f % k];
      const offset = new Float64Array(3 * n);
      for (let j = 0; j < z.length; j++)
        for (let i = 0; i < 3 * n; i++) offset[i] += z[j] * c[j][i];
      return pose.map((p, i) => {
        if (t.driver[f][i][0]) return p.slice();
        const q = world(
          [offset[3 * i], offset[3 * i + 1], offset[3 * i + 2]],
          axes[f],
        );
        return add(p, mul(q, Math.min(1, 0.2 / Math.max(1e-9, norm(q)))));
      });
    });
    return F.project(points, t, rest);
  }
  function scanMarker(d) {
    const t = d.trial,
      [trunk, ...arms] = t.chains;
    if (arms.length) return arms.at(-1).at(-1);
    const mid = (trunk.length - 1) / 2;
    return d.scan.score_ids
      .slice()
      .sort(
        (a, b) =>
          Math.abs(trunk.indexOf(a) - mid) - Math.abs(trunk.indexOf(b) - mid),
      )[0];
  }
  Object.assign(F, {
    checkScan,
    scanPackets,
    scanLog,
    scanCSV,
    scanProgram,
    scanEstimate,
    scanMarker,
  });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
