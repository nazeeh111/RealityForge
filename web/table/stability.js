// A diagnostic in the editable lab, separate from the frozen benchmark.
// Only a prospective or supplied grip program enters these comparisons.
(function (root) {
  "use strict";
  const K = root.RF_TABLE;
  function compression() {
    const wire = Array.from({ length: 16 }, (_, i) => [i * 0.04, 0]);
    const s = (a) => {
      const t = K.clamp(a, 0, 1);
      return t * t * (3 - 2 * t);
    };
    const ends = Array.from({ length: 62 }, (_, t) => [
      [
        [0, 0],
        [0.6 - 0.12 * (s((t - 4) / 22) - s((t - 38) / 22)), 0],
      ],
    ]);
    return K.session({
      format: "rf-planar-session/1",
      kind: "program",
      title: "Two ways to bend",
      turn_source: "fixed at zero",
      observations: null,
      trace: {},
      paths: {},
      program: {
        format: "rf-planar/2",
        dt: 0.25,
        start: [[wire], [wire.map((v) => v.slice())]],
        ends,
        turns: ends.map(() => [[0, 0]]),
        branch: [1],
        law: {
          stretch: 25,
          hub: 20,
          plug: 20,
          drag: 0.02,
          rounding: 0.04,
          memory: 1,
          hold: 1,
          step: 0.45,
          iterations: 8,
          law: "viscous",
        },
      },
    });
  }
  function branch(p, side) {
    if (side.some((v) => v !== 0))
      return K.validate({ ...p, format: "rf-planar/2", branch: side.slice() });
    const q = { ...p, format: "rf-planar/1" };
    delete q.branch;
    return K.validate(q);
  }
  function divergence(a, b, c) {
    let best = { gap: 0, tick: 2, node: 1 };
    for (let t = 2; t < a.length; t++)
      for (let j = 1; j < 15; j++) {
        const gap = 1000 * K.dist(a[t][c][j], b[t][c][j]);
        if (gap > best.gap) best = { gap, tick: t, node: j };
      }
    return best;
  }
  function diagnose(run, program, c) {
    if (!program.law.iterations) return run(program);
    const choices = program.branch ?? program.start[0].map(() => 0);
    const ref = run(program, choices);
    const first = ref.report.findIndex((row) => row[c][6] >= 2);
    if (first < 0) return ref;
    const event = ref.report[first][c],
      count = event[6] === 3 ? 2 : 1;
    const solve = (v) =>
      choices[c] === v
        ? ref.output
        : run(
            program,
            choices.map((k, i) => (i === c ? v : k)),
          ).output;
    const a = solve(1);
    // Two valid seeds need not give two distinct trajectories. When
    // only one lowers cost, compare it with the unmodified forecast.
    const b = solve(count === 2 ? -1 : 0);
    const other = choices[c] > 0 ? b : a;
    const check = divergence(a, b, c);
    return {
      ...ref,
      instability: {
        count,
        other,
        a,
        b,
        event,
        first,
        check,
        side: choices[c],
      },
    };
  }
  Object.assign(K, { branch, diagnose, compression, divergence });
})(globalThis);
