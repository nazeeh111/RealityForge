"""What if any one of the selected sites disappears for an entire motion?

A post hoc comparison with harmonic extension and advance knowledge of the
missing site. All methods see precisely the other K-1 readings per cycle.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.audit import windows
from benchmarks.io import digest, dump, read
from benchmarks.transfer import prior as family
from experiments.sweep.data import files, fit_set, get_trial, manifest, packet
from experiments.sweep.evaluate import metric, table
from experiments.sweep.packet import (
    Filter,
    Plan,
    harmonic,
    prior,
    residual,
    scored,
    sites,
    training,
)
from experiments.sweep.roster import NAMES, verify
from forge import delivery as d
from forge.engine import Timer, calibrate
from forge.identify import Calibration
from forge.projection import project
from forge.sources import DEFAULT, ROOT

RULES = ("zero", "harmonic", "advance", "restricted")


def fit_controls(t, errors, gain, j):
    """Refit with a known hardware fault. Use the identical time stencil.

    The phase order rotates. Eliminate one point from all four lag groups
    in each phase; keep identical regularization on surviving columns.
    """
    k = gain.plan.k
    bad = gain.plan.order[j]
    coef = np.zeros_like(gain.coef)
    penalty = np.repeat([0.001, 0.0015, 0.0025, 0.0035], 3 * k) ** 2
    graphs = []
    for phase in range(k):
        age, ids = gain.plan.phase(phase)
        live = ids != bad
        mask = np.tile(np.repeat(live, 3), 4)
        a = prior(t, age, ids, gain.rest)
        x, y = training(errors, age, ids)
        z = x[:, mask]
        reg = penalty[mask] * len(z)
        coef[phase, mask] = np.linalg.solve(
            z.T @ z + np.diag(reg), z.T @ y + reg[:, None] * a[mask]
        )
        h = harmonic(t, ids[live], gain.rest)
        mat = np.eye(3 * k)
        hidden = np.repeat(~live, 3)
        mat[hidden] = 0
        mat[np.ix_(hidden, ~hidden)] = h[:, 3 * bad : 3 * (bad + 1)].T
        graphs.append(mat)
    return Filter(gain.plan, coef, gain.rest), graphs


def fill(features, graphs):
    n = len(features.raw)
    k = len(graphs)
    x = features.raw.reshape(n, 4, 3 * k)
    y = np.empty_like(x)
    for phase, matrix in enumerate(graphs):
        y[phase::k] = x[phase::k] @ matrix.T
    # Preserve pre-acquisition zeros even when a neighbor has started.
    return np.where(features.missing, y.reshape(n, -1), features.raw)


def remove(z, k, j):
    ok = np.arange(len(z)) % k != j
    return d.Deliveries(
        np.where(ok, np.arange(len(z)) + 3, -1), np.where(ok[:, None], z, 0.0)
    )


def compare(t, gain, p, controls, base, available):
    feats = d.history(t, gain, base, available)
    advance, graphs = controls
    naive = d.estimate(t, gain, base, feats, p, reduced=False)
    shape = d.estimate(t, gain, base, feats, p, reduced=False, raw=fill(feats, graphs))
    fixed = d.estimate(t, advance, base, feats, p, reduced=False)
    chosen = d.estimate(t, gain, base, feats, p)
    # Once the full history exists, every missing slot has the same
    # address in the site order. The two restricted solves then coincide.
    start = 2 + 9 * gain.plan.k
    delta = (
        float(np.max(abs(fixed[start:] - chosen[start:]))) if len(base) > start else 0.0
    )
    if delta > 1e-9:
        raise ValueError("Arrival and reduced hardware solves disagree")
    return dict(zip(RULES, (naive, shape, fixed, chosen), strict=True)), delta


def subject(root, name, meta, entry):
    folder = root / name
    timer = Timer()
    timer.start()
    ts, ys = fit_set(folder, meta, entry)
    forbidden = set().union(*(windows(y) for y in ys))
    cal = Calibration.prepare(ts, ys)
    world, states = calibrate(cal, "revision", family(name))
    errors = []
    for t, y, state in zip(ts, ys, states, strict=True):
        x = project(world.learner.predict(t, state), t, world.geometry.rest)
        errors.append(residual(t, x, y))
    timer.stop("calibration")
    timer.start()
    plan = Plan(sites(ts[0]))
    h = Filter.fit(ts[0], errors, plan, cal.geometry.rest)
    p = d.precision(errors, plan)
    timer.stop("common")
    timer.start()
    controls = [fit_controls(ts[0], errors, h, j) for j in range(plan.k)]
    timer.stop("advance")
    lines = []
    for rec in entry["clips"]:
        t = get_trial(folder, meta, rec)
        z = packet(folder, rec, "cycle")
        timer.start()
        base = world.forecast(t)[0]["hybrid"]
        timer.stop("base")
        timer.start()
        results = [
            compare(t, h, p, block, base, remove(z, plan.k, j))
            for j, block in enumerate(controls)
        ]
        timer.stop("replay")
        timer.start()
        y = files(folder / "outcomes" / (rec["key"] + ".npz"), rec["truth"], ["y"])["y"]
        if not np.array_equal(y[plan.index(t)], z) or forbidden.intersection(
            windows(y)
        ):
            raise ValueError("Wrong or overlapping clip")
        for j, (out, delta) in enumerate(results):
            for arm, x in out.items():
                lines.append(
                    {
                        "object": name,
                        "clip": rec["key"],
                        "slot": j,
                        "id": plan.order[j],
                        "rule": arm,
                        "after_max_m": delta,
                        **metric(t, y, x[:, scored(t)]),
                    }
                )
        timer.stop("score")
    return {"scores": lines, "costs": timer.costs}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEFAULT / "sweep")
    cli.add_argument("--out", type=Path, default=DEFAULT / "missing-sites")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    path = args.out.resolve()
    if (
        not path.is_relative_to(DEFAULT.resolve())
        or path == DEFAULT.resolve()
        or path.exists() != args.resume
        or (path / "summary").exists()
    ):
        cli.error("Use a fresh path under work/ or resume an interrupted comparison")
    path.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    info = manifest(args.root)
    expected = read(ROOT / "results/sweep/receipts.json")["input"]
    ids = verify()
    stamp = {
        "procedure": digest(Path(__file__)),
        "delivery": digest(ROOT / "forge/delivery.py"),
        "inventory": digest(args.root / "prepared.json"),
    }
    rows, stats = [], []
    for name in NAMES:
        chosen = info[name]
        if chosen["sources"] != expected[name]["sources"] or [
            x["recording"] for x in chosen["clips"]
        ] != [x["recording"] for x in expected[name]["clips"]]:
            raise ValueError("Different recordings")
        dest = path / (name + ".json")
        if not dest.exists():
            data = subject(args.root, name, ids[name], chosen)
            dump(dest, {"object": name, "sign": stamp, **data})
        record = read(dest)
        if record["object"] != name or record["sign"] != stamp:
            raise ValueError("Different analysis")
        rows.extend(record["scores"])
        stats.extend(
            {"object": name, "phase": phase, **v}
            for phase, v in record["costs"].items()
        )
        print(
            "Replayed", name, len(chosen["sites"]), "missing-site scenarios", flush=True
        )
    report = path / "summary"
    report.mkdir()
    table(report / "sites.csv", rows)
    table(report / "site_costs.csv", stats)
    dump(report / "site_receipt.json", stamp)


if __name__ == "__main__":
    main()
