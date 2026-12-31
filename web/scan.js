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
    if (m.precision !== undefined) checkPrecision(m);
    if (d.arrivals !== undefined) checkArrivals(d);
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
    check(d.arrivals === undefined, "Export the timed arrival log separately.");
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

  // The fitted precision is a scaled inverse second moment on raw
  // innovation slots. Treat a slot before the first frame as a known zero.
  // A missing slot is eliminated independently at every output tick.
  function completeSlots(raw, missing, precision) {
    const n = missing.length;
    if (!n) return;
    const l = new Float64Array(n * n),
      rhs = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const row = precision[missing[i]];
      for (let j = 0; j <= i; j++) {
        let s = row[missing[j]];
        for (let a = 0; a < j; a++) s -= l[i * n + a] * l[j * n + a];
        if (i === j) {
          check(
            s > 1e-14 && Number.isFinite(s),
            "Singular calibration. Refit before using this log.",
          );
          l[i * n + j] = Math.sqrt(s);
        } else l[i * n + j] = s / l[j * n + j];
      }
      let v = 0;
      for (let a = 0; a < raw.length; a++) v -= row[a] * raw[a];
      for (let a = 0; a < i; a++) v -= l[i * n + a] * rhs[a];
      rhs[i] = v / l[i * n + i];
    }
    for (let i = n - 1; i >= 0; i--) {
      let v = rhs[i];
      for (let a = i + 1; a < n; a++) v -= l[a * n + i] * raw[missing[a]];
      raw[missing[i]] = v / l[i * n + i];
    }
  }

  function checkPrecision(m) {
    const k = m.sites.length,
      d = 12 * k,
      p = m.precision;
    check(
      Array.isArray(p) &&
        p.length === k &&
        p.every(
          (g) =>
            Array.isArray(g) &&
            g.length === d &&
            g.every(
              (row) =>
                Array.isArray(row) &&
                row.length === d &&
                row.every(
                  (x) => Number.isFinite(x) && Math.abs(x) <= 1.00000001,
                ),
            ),
        ),
      "Timed logs require an arrival model. Fit the program with --with-gaps.",
    );
    for (const matrix of p) {
      for (let i = 0; i < d; i++)
        for (let j = 0; j < i; j++)
          check(
            Math.abs(matrix[i][j] - matrix[j][i]) <= 1e-12,
            "Expected symmetric calibration data.",
          );
      completeSlots(
        new Float64Array(d),
        indices(d, (i) => i),
        matrix,
      );
    }
  }

  const arrivalHeader = "arrival,frame,id,x,y,z";
  function checkArrivals(d) {
    check(
      d.scan.precision &&
        !d.stream &&
        (!d.observation ||
          d.source?.separate_sensor === true ||
          (d.demoOutage === true &&
            d.observation &&
            !d.source?.separate_sensor)) &&
        Array.isArray(d.arrivals) &&
        d.arrivals.length <= d.trial.driver.length - 3,
      "Supply one timed log and keep the reference separate.",
    );
    const seen = new Set(),
      order = d.scan.sites;
    let previous = 2;
    for (const row of d.arrivals) {
      check(
        Array.isArray(row) && row.length === 6,
        "Each delivery needs arrival, capture tick, point ID and XYZ.",
      );
      const [at, s, id, ...xyz] = row;
      check(
        [at, s, id].every(Number.isInteger) &&
          at >= previous &&
          at < d.trial.driver.length &&
          s >= 2 &&
          at > s &&
          !seen.has(s) &&
          id === order[(s - 2) % order.length] &&
          xyz.every((x) => Number.isFinite(x) && Math.abs(x) <= 100),
        "Invalid or repeated reading. Sort by arrival, verify IDs and supply positions in metres.",
      );
      if (d.demoOutage === true)
        check(
          d.observation && xyz.every((v, j) => v === d.observation[s][id][j]),
          "An interrupted replay must use samples from the same reference.",
        );
      previous = at;
      seen.add(s);
    }
  }

  function arrivalLog(d, source) {
    check(
      !d.observation,
      "Open the matching program without its reference before attaching a log.",
    );
    checkPrecision(d.scan);
    const lines = source
      .replace(/^\ufeff/, "")
      .trim()
      .split(/\r?\n/);
    check(
      lines.shift() === arrivalHeader,
      "Expected a timed CSV log in metres.",
    );
    const rows = lines.map((line) => {
      const r = line.split(",");
      check(
        r.length === 6 &&
          r.slice(0, 3).every((x) => /^\d+$/.test(x)) &&
          r
            .slice(3)
            .every((x) =>
              /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(x.trim()),
            ),
        "Enter integer arrival, frame, point ID and three metric coordinates.",
      );
      return r.map(Number);
    });
    checkArrivals({ ...d, stream: undefined, arrivals: rows });
    return rows;
  }

  function arrivalCSV(d) {
    checkArrivals(d);
    return [arrivalHeader, ...d.arrivals.map((row) => row.join(",")), ""].join(
      "\n",
    );
  }

  function outage(d) {
    check(
      !d.source?.separate_sensor &&
        d.observation &&
        !d.stream &&
        !d.arrivals &&
        d.scan.precision &&
        d.trial.driver.length >= 170,
      "Use a full recording and a program fitted for timed logs.",
    );
    const rows = [];
    scanPackets(d).forEach((xyz, j) => {
      const s = j + 2,
        at = s + 1 + ((j * 7) % 5);
      if ((s >= 72 && s < 122) || j % 7 === 3 || at >= d.trial.driver.length)
        return;
      rows.push([at, s, d.scan.sites[j % d.scan.sites.length], ...xyz]);
    });
    rows.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return { ...d, arrivals: rows, demoOutage: true };
  }

  function arrivalEstimate(d, base) {
    checkScan(d);
    checkArrivals(d);
    const t = d.trial,
      m = d.scan,
      k = m.sites.length;
    const seen = Array(t.driver.length).fill(null),
      events = indices(t.driver.length, () => []);
    const [a, b] = t.frame;
    const axes = t.driver.map((p) => basis(sub(p[b].slice(1), p[a].slice(1))));
    let expired = 0,
      delayed = 0;
    for (const row of d.arrivals) {
      const [at, s, id, ...xyz] = row;
      if (at > s + 1) delayed++;
      if (at > s + 9 * k) {
        expired++;
        continue;
      }
      events[at].push(row);
      seen[s] = { at, v: local(sub(xyz, base[s][id]), axes[s]) };
    }
    const status = [],
      visits = new Set();
    function features(f) {
      const raw = new Array(12 * k).fill(0),
        missing = [];
      let i = 0,
        known = 0,
        latest = -1;
      for (const lag of [0, 1, 3, 8])
        for (let j = 0; j < k; j++, i += 3) {
          const s = f - 1 - j - lag * k;
          if (s < 2) continue;
          const v = seen[s];
          if (!v || v.at > f) missing.push(i, i + 1, i + 2);
          else {
            for (let a = 0; a < 3; a++) raw[i + a] = v.v[a];
            if (s > latest) latest = s;
            visits.add(s);
            known++;
          }
        }
      const received = events[f];
      const newest = received.reduce(
        (best, row) => (!best || row[1] > best[1] ? row : best),
        null,
      );
      status[f] = {
        known,
        absent: missing.length / 3,
        latest,
        newest,
        delivered: received.length,
      };
      if (!known) return null;
      completeSlots(raw, missing, m.precision[f % k]);
      return indices(4, (j) => raw.slice(j * 3 * k, (j + 1) * 3 * k));
    }
    const estimate = applyFilter(t, m, d.world.rest, base, axes, features);
    let fallback = 0,
      start = 0,
      longest = 0,
      span = 0;
    for (let f = 2; f < estimate.length; f++) {
      if (!status[f].known) {
        estimate[f] = base[f].map((p) => p.slice());
        fallback++;
        span++;
        if (span > longest) {
          longest = span;
          start = f - span + 1;
        }
      } else span = 0;
    }
    return {
      estimate,
      status,
      fallback,
      first: start,
      longest,
      delayed,
      expired,
      used: visits.size,
      lost: t.driver.length - 3 - d.arrivals.length,
    };
  }

  function scanEstimate(t, filter, rest, base, packets) {
    const sites = filter.sites,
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
    return applyFilter(t, filter, rest, base, axes, (f) =>
      [0, 1, 3, 8].map((lag) =>
        indices(k, (i) => values[f - 3 - i - lag * k] || zero).flat(),
      ),
    );
  }

  function applyFilter(t, filter, rest, base, axes, features) {
    const n = t.start[1].length,
      k = filter.sites.length;
    const points = base.map((pose, f) => {
      if (f < 2) return pose.map((v) => v.slice());
      const slots = features(f);
      if (!slots) return pose.map((v) => v.slice());
      const [u, v, w, x] = slots;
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
    arrivalEstimate,
    arrivalCSV,
    arrivalLog,
    arrivalHeader,
    outage,
    scanMarker,
  });
})(typeof module !== "undefined" ? require("./kernel.js") : window.Forge);
