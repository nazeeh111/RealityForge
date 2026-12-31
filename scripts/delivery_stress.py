"""Retrospective delivery simulation on the 294 already scored recordings.

Samples are actual scheduled coordinates. Network conditions and extra noise
are synthetic. No new specimen or contact label enters this analysis.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.audit import windows
from benchmarks.io import digest, dump, read
from benchmarks.transfer import prior
from experiments.sweep.data import files, fit_set, get_trial, manifest, packet
from experiments.sweep.evaluate import FIELDS, means, metric, table
from experiments.sweep.packet import residual, scored
from experiments.sweep.roster import NAMES, verify
from forge import delivery as d
from forge.engine import Timer, calibrate
from forge.identify import Calibration
from forge.projection import project
from forge.readout import fit_family
from forge.sources import DEFAULT, ROOT
from forge.world import axes

SCENES = (
    "complete",
    "loss20",
    "loss50",
    "outage",
    "one_site",
    "jitter",
    "jitter_noise",
)
RULES = ("grips", "zero", "hold", "interpolate", "restricted")
DIR = ROOT / "results/sweep"
MODES = (0.0, 0.003)


def schedules(z, k, name, clip):
    """Replay the exact 20% mask used in the earlier channel stress test."""
    rng = np.random.default_rng([31519, NAMES.index(name), int(clip)])
    noise = rng.normal(size=z.shape)
    keep = rng.uniform(size=len(z))
    s = np.arange(len(z)) + 2
    delay = rng.integers(1, 6, len(z))

    def packets(mask, delay=1, sd=0.0):
        a = s + delay
        ok = mask & (a < len(z) + 3)
        return d.Deliveries(
            np.where(ok, a, -1), np.where(ok[:, None], z + sd * noise, 0.0)
        )

    yield "complete", packets(s >= 2), 0.0
    yield "loss20", packets(keep >= 0.2), 0.0
    yield "loss50", packets(keep >= 0.5), 0.0
    # Four half-second gaps separated by 70 ticks of normal sampling.
    yield "outage", packets((s - 2) % 120 < 70), 0.0
    yield "one_site", packets((s - 2) % k != 1), 0.0
    yield "jitter", packets(keep >= 0.2, delay), 0.0
    yield "jitter_noise", packets(keep >= 0.2, delay, 0.003), 0.003


def temporal(t, h, base, r, features):
    """Control estimates using measured innovations at the same site.

    At tick f, use only arrivals at or before f. Keep the same maximum
    history of 9K samples. A later acquisition can fill an earlier slot
    only after that later measurement has actually arrived.
    """
    k = h.plan.k
    s, ids = h.plan.index(t)
    n = len(base)
    rot = axes(t.driver[:, :, 1:], t.frame)
    values = np.einsum("ti,tij->tj", r.xyz - base[s, ids], rot[s])
    vals = np.concatenate((values, np.zeros((1, 3))))
    # Slot i is the latest scheduled reading for a given site. The next
    # eight possible readings of that site have increasing age.
    age = 1 + np.arange(k)[None, :] + k * np.arange(9)[:, None]
    f = np.arange(n)[:, None, None]
    j = f - age - 2
    idx = np.maximum(0, j)
    ok = (j >= 0) & (r.arrival[idx] >= 0) & (r.arrival[idx] <= f)
    past, linear = [], []
    for lag in d.LAGS:
        lo = np.argmax(ok[:, lag:, :], axis=1) + lag
        hi = lag - np.argmax(ok[:, lag::-1, :], axis=1)
        left = ok[:, lag:, :].any(1)
        right = ok[:, lag::-1, :].any(1)
        valid = j[:, lag, :] >= 0
        f0 = np.arange(n)[:, None]
        i0 = np.arange(k)[None, :]
        a = vals[np.where(left & valid, j[f0, lo, i0], -1)]
        b = vals[np.where(right & valid, j[f0, hi, i0], -1)]
        alpha = np.where(left, (lo - lag) / np.maximum(1, lo - hi), 1.0)
        alpha = np.where(right, alpha, 0.0)
        past.append(a)
        linear.append(a + (b - a) * alpha[:, :, None])
    ob = ~features.missing
    for rows in (past, linear):
        raw = np.concatenate(rows, axis=1).reshape(n, -1)
        np.testing.assert_array_equal(raw[ob], features.raw[ob])
        yield raw


def predict(t, h, p, base, r):
    history = d.history(t, h, base, r)
    held, interpolated = temporal(t, h, base, r, history)
    out = {"grips": base}
    for name, raw in (
        ("zero", history.raw),
        ("hold", held),
        ("interpolate", interpolated),
        ("restricted", history.raw),
    ):
        out[name] = d.estimate(
            t, h, base, history, p, reduced=name == "restricted", raw=raw
        )
    return out, history.report


def deploy(ts, ys, name, timer):
    timer.start()
    cal = Calibration.prepare(ts, ys)
    obj, states = calibrate(cal, "revision", prior(name))
    residuals = []
    for t, y, state in zip(ts, ys, states, strict=True):
        x = project(obj.learner.predict(t, state), t, obj.geometry.rest)
        residuals.append(residual(t, x, y))
    timer.stop("mechanical_fit")
    timer.start()
    fits = fit_family(ts, residuals, cal.geometry.rest, MODES)
    timer.stop("fit")
    timer.start()
    matrices = {sd: d.precision(residuals, g.plan, sd) for sd, g in fits.items()}
    timer.stop("precision")
    return obj, fits, matrices


def run_task(task):
    home, output, name, meta, entry, sign = task
    stamp = output / (name + ".json")
    if stamp.exists():
        row = read(stamp)
        if row["sign"] != sign or row["object"] != name:
            raise ValueError("Previous delivery audit differs")
        print("Verified", name, flush=True)
        return row
    folder = home / name
    timer = Timer()
    timer.start()
    ts, ys = fit_set(folder, meta, entry)
    forbidden = set().union(*(windows(y) for y in ys))
    timer.stop("prepare")
    obj, fits, matrices = deploy(ts, ys, name, timer)
    rows = []
    logs = []
    for ix, rec in enumerate(entry["clips"]):
        key = rec["key"]
        t = get_trial(folder, meta, rec)
        z = packet(folder, rec, "cycle")
        mask = scored(t)
        plan = fits[0.0].plan
        timer.start()
        base = obj.forecast(t)[0]["hybrid"]
        timer.stop("rollout")
        trials = {}
        for label, r, sd in schedules(z, plan.k, name, key):
            timer.start()
            h, p = fits[sd], matrices[sd]
            out, status = predict(t, h, p, base, r)
            timer.stop("estimators")
            if label == "complete":
                standard = h.apply(t, base, z)
                for rule in RULES[1:]:
                    np.testing.assert_allclose(
                        out[rule][3:], standard[3:], rtol=0, atol=1e-11
                    )
            if ix == 0 and label in ("jitter", "jitter_noise"):
                # Withhold all subsequent packets. No past estimate may change.
                for f in (19, 205, 439):
                    keep = r.arrival < f
                    short = d.Deliveries(
                        np.where(keep, r.arrival, -1),
                        np.where(keep[:, None], r.xyz, 0.0),
                    )
                    ret, _ = predict(t, h, p, base, short)
                    for arm in RULES:
                        np.testing.assert_allclose(
                            ret[arm][:f], out[arm][:f], rtol=0, atol=1e-12
                        )
            logs.append({"object": name, "clip": key, "case": label, **status})
            trials[label] = {arm: x[:, mask] for arm, x in out.items()}
        timer.start()
        # The reference is opened only after all seven conditions are complete.
        y = files(folder / "outcomes" / (key + ".npz"), rec["truth"], ["y"])["y"]
        if not np.array_equal(y[plan.index(t)], z) or forbidden.intersection(
            windows(y)
        ):
            raise ValueError("Incorrect or repeated calibration motion")
        for case, block in trials.items():
            for arm, values in block.items():
                rows.append(
                    {
                        "object": name,
                        "clip": key,
                        "case": case,
                        "rule": arm,
                        **metric(t, y, values),
                    }
                )
        timer.stop("score")
    result = {
        "object": name,
        "sign": sign,
        "scores": rows,
        "events": logs,
        "cpu": timer.costs,
    }
    dump(stamp, result)
    print("Checked", name, len(rows), "motion estimates", flush=True)
    return result


def summarize(rows, meta):
    lookup = {(r["object"], r["clip"], r["case"], r["rule"]): r for r in rows}
    if len(rows) != len(lookup) or len(rows) != len(SCENES) * len(RULES) * 294:
        raise ValueError("Missing or duplicated recording")
    objects, average = [], []
    for case in SCENES:
        for rule in RULES:
            block = []
            for name in NAMES:
                trials = [
                    lookup[name, f"{i:03d}", case, rule]
                    for i in range(len(meta[name]["targets"]))
                ]
                scores = means([{k: float(r[k]) for k in FIELDS} for r in trials])
                objects.append({"object": name, "case": case, "rule": rule, **scores})
                block.append(scores)
            average.append({"case": case, "rule": rule, **means(block)})
    return objects, average


def identity(home):
    sources = [
        ROOT / x
        for x in (
            "forge/delivery.py",
            "forge/readout.py",
            "scripts/delivery_stress.py",
            "experiments/sweep/lock.json",
        )
    ]
    return {
        "code": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "input": digest(home / "prepared.json"),
        "study": digest(DIR / "decision.json"),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEFAULT / "sweep")
    cli.add_argument("--out", type=Path, default=DEFAULT / "arrival-audit")
    cli.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    meta = verify()
    entries = manifest(args.root)
    published = read(DIR / "receipts.json")["input"]
    for name, entry in entries.items():
        if entry["sources"] != published[name]["sources"] or [
            q["recording"] for q in entry["clips"]
        ] != [q["recording"] for q in published[name]["clips"]]:
            raise ValueError("Different source recordings")
    path = args.out.resolve()
    if (
        not path.is_relative_to(DEFAULT.resolve())
        or path.exists() != args.resume
        or path == DEFAULT.resolve()
        or (path / "summary").exists()
    ):
        cli.error("Choose a new folder under work/ or resume an interrupted audit")
    path.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    stamp = path / "audit.json"
    sign = identity(args.root)
    if args.resume:
        if read(stamp) != sign:
            raise ValueError("Changed inputs or code")
    else:
        dump(stamp, sign)
    with ProcessPoolExecutor(args.jobs) as pool:
        tasks = [(args.root, path, n, meta[n], entries[n], sign) for n in NAMES]
        resolved = list(pool.map(run_task, tasks))
    rows = [r for task in resolved for r in task["scores"]]
    events = [r for task in resolved for r in task["events"]]
    costs = [
        {"object": task["object"], "phase": phase, **v}
        for task in resolved
        for phase, v in task["cpu"].items()
    ]
    objects, average = summarize(rows, meta)
    if sign != identity(args.root):
        raise ValueError("Changed run")
    report = path / "summary"
    report.mkdir()
    table(report / "objects.csv", objects)
    table(report / "means.csv", average)
    table(report / "timing.csv", costs)
    table(report / "events.csv", events)
    table(report / "sequences.csv", rows)
    dump(
        report / "receipt.json",
        {
            "scope": "Recorded trajectories, synthetic delivery disturbances, post hoc",
            **sign,
        },
    )


if __name__ == "__main__":
    main()
