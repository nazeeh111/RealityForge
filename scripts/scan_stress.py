"""Post hoc synthetic measurement corruption on the seven-study release.

All previously scored motion outputs remain unchanged. No input traces or
new calibration coefficients leave the ignored workspace.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.io import digest, dump, read
from benchmarks.transfer import prior
from experiments.sweep.data import files, fit_set, get_trial, manifest, packet
from experiments.sweep.evaluate import means, metric, table
from experiments.sweep.forecast import seal
from experiments.sweep.packet import Filter, residual, scored
from experiments.sweep.roster import NAMES, verify
from forge.engine import calibrate
from forge.identify import Calibration
from forge.projection import project
from forge.readout import fit_family
from forge.sources import DEFAULT, ROOT

SD = (0.001, 0.003, 0.010)


def corrupt(traces, true, plan, t, rng):
    ticks, ids = plan.index(t)
    standard = rng.normal(size=traces.shape)
    yield "recorded", traces, 0.0
    for sd in SD:
        x = traces + sd * standard
        key = f"{round(sd * 1000)}mm"
        yield "noise_" + key, x, 0.0
        yield "aware_" + key, x, sd
        yield "clean_fit_" + key, traces, sd
    yield "x_bias_5mm", traces + [0.005, 0.0, 0.0], 0.0
    # Sample only the same addressed site at earlier times. The tested
    # correction is unaware of the resulting timing offset.
    for shift in (1, 3):
        yield f"late_{shift}", true[np.maximum(1, ticks - shift), ids], 0.0
    # A held value is a simulation of a receiver with a hold-on-loss
    # policy. The packet validator in the shipped lab rejects missing rows.
    mask = rng.uniform(size=len(traces))
    for prob in (0.05, 0.20):
        z = traces.copy()
        last = t.start[1].copy()
        for j, site in enumerate(ids):
            if mask[j] < prob:
                z[j] = last[site]
            last[site] = z[j]
        yield f"hold_{round(prob * 100)}", z, 0.0


def run_object(root, name, meta, data):
    base = root / name
    times = {}
    now = process_time()
    ts, ys = fit_set(base, meta, data)
    cal = Calibration.prepare(ts, ys)
    world, states = calibrate(cal, "revision", prior(name))
    e = []
    for u, v, state in zip(ts, ys, states, strict=True):
        p = project(world.learner.predict(u, state), u, world.geometry.rest)
        e.append(residual(u, p, v))
    times["mechanical_fit"] = process_time() - now
    now = process_time()
    gains = fit_family(ts, e, cal.geometry.rest, (0.0, *SD))
    plan = gains[0.0].plan
    exact = Filter.fit(ts[0], e, plan, cal.geometry.rest)
    np.testing.assert_allclose(gains[0.0].coef, exact.coef, rtol=1.0e-11, atol=1.0e-12)
    times["filters_including_check"] = process_time() - now
    committed = read(base / "commitment.json")["commits"]
    output = []
    now = process_time()
    for row in data["clips"]:
        key = row["key"]
        t = get_trial(base, meta, row)
        z = packet(base, row, "cycle")
        y = files(base / "outcomes" / (key + ".npz"), row["truth"], ["y"])["y"]
        if not np.array_equal(z, y[plan.index(t)]):
            raise ValueError("Unexpected input stream")
        p = world.forecast(t)[0]["hybrid"]
        file = base / "predicted" / (key + ".npz")
        if digest(file) != committed[key]["sensor"]:
            raise ValueError("Mismatched prediction")
        with np.load(file, allow_pickle=False) as archive:
            expected = archive["revision_cycle"]
        mask = scored(t)
        rng = np.random.default_rng([31519, NAMES.index(name), int(key)])
        for label, sample, fit in corrupt(z, y, plan, t, rng):
            q = gains[fit].apply(t, p, sample)[:, mask]
            if label == "recorded":
                np.testing.assert_allclose(q, expected, rtol=0.0, atol=1e-6)
            output.append(
                {"object": name, "clip": key, "condition": label, **metric(t, y, q)}
            )
    times["rollout_and_grading"] = process_time() - now
    print(name, len(output), "complete", flush=True)
    return output, times


def summarize(rows):
    lookup = {(r["object"], r["clip"], r["condition"]): r for r in rows}
    if len(rows) != len(lookup):
        raise ValueError("Duplicate conditions")
    conditions = sorted({r["condition"] for r in rows})
    if len(conditions) != 15 or len(rows) != 15 * 294:
        raise ValueError("Incomplete sensitivity table")
    meta = verify()
    obj = []
    avg = []
    for code in conditions:
        local = []
        for name in NAMES:
            n = len(meta[name]["targets"])
            g = means([lookup[name, f"{j:03d}", code] for j in range(n)])
            obj.append({"object": name, "condition": code, **g})
            local.append(g)
        avg.append({"condition": code, **means(local)})
    return obj, avg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT / "sweep")
    p.add_argument("--report", type=Path, default=DEFAULT / "scan-stress")
    p.add_argument("--jobs", choices=range(1, 9), type=int, default=1)
    args = p.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    registered = ROOT / "results/sweep"
    if read(args.run / "sealed.json") != seal(args.run):
        raise ValueError("Run the original study first")
    if read(registered / "decision.json")["failed_clips"] != 0:
        raise ValueError("Requires the complete published inventory")
    inputs = manifest(args.run)
    meta = verify()
    rows = []
    costs = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        work = {
            name: pool.submit(run_object, args.run, name, meta[name], inputs[name])
            for name in NAMES
        }
        for key, task in work.items():
            result, costs[key] = task.result()
            rows.extend(result)
    obj, avg = summarize(rows)
    out = args.report
    out.mkdir(parents=True)
    table(out / "sequences.csv", rows)
    table(out / "objects.csv", obj)
    table(out / "means.csv", avg)
    dump(
        out / "analysis.json",
        {
            "post_hoc": True,
            "disturbances": "simulated",
            "reference": digest(registered / "decision.json"),
            "cpu_s": costs,
        },
    )
    for row in avg:
        print(row["condition"], row["mm"], row["response_mm"], flush=True)


if __name__ == "__main__":
    main()
