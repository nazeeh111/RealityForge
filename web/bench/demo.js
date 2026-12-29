// Procedural fixture, expressed in nominal degrees, newtons and newton metres.
// No signal or fitted coefficient comes from a recording.
(function (root) {
  const list = (n, f) => Array.from({ length: n }, (_, i) => f(i));
  const wave = list(
    5000,
    (i) =>
      29 * Math.sin(i * 0.012 + 1) +
      11 * Math.sin(i * 0.023) +
      3 * Math.cos(i * 0.064),
  );
  const x = root.RF_B.features(wave);
  function coefficients(j, mode) {
    const w = list(36, () => Array(6).fill(0));
    const load = [-0.04, 0.04, 1.1, -1][j];
    w[35] = [0.02 * load, 0.03, -0.23 + 0.012 * load, 0.005, -0.006, 0.004];
    w[0] = [0.072, 0.019, 0.082 * load, 0.00023, 0.009, 0.003];
    w[2] = [0.005, -0.015, -0.315, 0.001, -0.00024 * load, 0.00017];
    w[6] = [-0.012, 0.008, 0.018, -0.00025, 0.00032, 0.00005];
    w[9][2] = -0.06;
    w[12] = [0.014 * load, 0.005, -0.016, 0.00033, -0.00033, -0.00015];
    if (mode !== "fixed") {
      w[16][2] = -0.054;
      w[20][0] = -0.013 * load;
      w[27][2] = 0.04 * load;
      w[4][4] = 0.0008 * load;
    }
    if (mode === "choose") {
      w[12][2] = -0.022;
      w[16][2] = 0;
    }
    return w;
  }
  const laws = Object.fromEntries(
    ["fixed", "bank", "choose"].map((name) => [
      name,
      list(4, (i) => coefficients(i, name)),
    ]),
  );
  const phase = laws.bank.map((a) =>
    root.RF_B.evaluate(x, a).map((y) => Array.from(y)),
  );
  const noise = [0.012, 0.012, 0.017, 0.00045, 0.0005, 0.00022];
  const observed = wave.map((a, i) =>
    phase[2][i].map(
      (v, c) =>
        1.18 * v -
        0.18 * phase[3][i][c] +
        noise[c] *
          (0.55 * Math.cos(i * 0.74 + c) +
            0.46 * Math.sin(i * 0.153 + c) +
            0.4 * Math.cos(i * 0.055) +
            0.16 * c) +
        (c === 2 ? 0.033 * Math.sin(0.018 * i + 0.2) : 0),
    ),
  );
  // The synthetic fixture uses four illustrative reading schedules.
  root.RF_BENCH = {
    format: "realityforge.bench/1",
    label: "Synthetic example",
    grams: 10,
    dt: 0.02,
    cutoff: 1000,
    noise,
    angle: wave,
    observed,
    laws,
    phase,
    schedules: {
      start: [0, 1],
      first: list(16, (i) => i),
      uniform: [0, ...list(15, (i) => Math.round(1 + (i * 998) / 14))],
      dense: list(1000, (i) => i),
    },
  };
})(globalThis);
