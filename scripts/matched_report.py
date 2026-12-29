"""Aggregate matched perturbations or verify the published per-motion table."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import itertools
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.sweep.roster import NAMES, verify
from forge.sources import ROOT
from scripts.matched import COLUMNS, LEVELS, REPEATS, SEED, estimate, fingerprint

HERE = ROOT / "results/exploratory/paired"
REFERENCE = ROOT / "results/sweep"
BASES = ("transport", "delay", "revision", "preload")
DRAWS = [(-1, 0), *itertools.product(range(REPEATS), LEVELS)]
MEASURES = ("mm", "motion_mm")


def pack(run, report):
    run_info = read(run / "run.json")
    if run_info != {
        "code": fingerprint(),
        "smoke": False,
        "seed": SEED,
        "repeats": REPEATS,
        "post_hoc": True,
        "levels_mm": list(LEVELS),
    }:
        raise ValueError("Unexpected comparison design")
    if report.exists():
        raise FileExistsError(report)
    report.mkdir(parents=True)
    archive = report / "scores.csv.gz"
    records = {}
    with (
        archive.open("wb") as sink,
        gzip.GzipFile(filename="", mode="wb", fileobj=sink, mtime=0) as writer,
    ):
        writer.write(COLUMNS.encode())
        for name in NAMES:
            receipt = read(run / (name + ".json"))
            raw = run / (name + ".csv.gz")
            if (
                receipt["digest"] != digest(raw)
                or receipt["name"] != name
                or receipt["code"] != run_info["code"]
            ):
                raise ValueError("Changed simulation result")
            block = gzip.decompress(raw.read_bytes())
            writer.write(block)
            records[name] = receipt
    dump(
        report / "measurements.json",
        {"replay": records, "plan": run_info, "archive": digest(archive)},
    )


def reference():
    with (REFERENCE / "sequences.csv").open(newline="") as f:
        return {
            (r["object"], r["clip"], r["method"]): (
                float(r["mm"]),
                float(r["response_mm"]),
            )
            for r in csv.DictReader(f)
        }


def one(name, roster, prior, cost, block, nominal):
    sites = prior["input"][name]["sites"]
    choice = prior["forecasts"][name]["fit"]["fixed_choice"]
    labels = [f"{j:03d}" for j in range(len(roster[name]["targets"]))]
    if (
        cost["chosen_in_original_calibration"] != choice
        or cost["repeats"] != REPEATS
        or not 0 <= cost["maximum_nominal_gap_m"] <= 1.0e-6
        or cost["name"] != name
        or cost["code"] != fingerprint()
    ):
        raise ValueError("Unexpected calibration")
    np.testing.assert_allclose(
        cost["calibration_sd_ratio"],
        [estimate(name, i) for i in range(REPEATS)],
        atol=1e-12,
        rtol=0.0,
    )
    static = sorted(
        f"{base}_{w}{j}" for base in BASES for w in ("short", "wide") for j in sites
    )
    names = static + [f"{base}_{plan}" for base in BASES for plan in ("burst", "cycle")]
    index = {key: i for i, key in enumerate(names)}
    pos = {d: j for j, d in enumerate(DRAWS)}
    cube = np.full((len(DRAWS), len(names), len(labels), 2), np.nan)
    count = 0
    for obj, key, r, sd, method, f, g in block:
        j = int(key)
        xyz = (pos[int(r), int(sd)], index[method], j)
        if (
            obj != name
            or not 0 <= j < len(labels)
            or labels[j] != key
            or not np.isnan(cube[xyz][0])
        ):
            raise ValueError("Wrong or duplicated score")
        cube[xyz] = (float(f), float(g))
        count += 1
    if count != cost["rows"] or not np.isfinite(cube).all() or cube.min() < 0:
        raise ValueError("Incomplete or nonfinite scores")
    expected = np.array([[nominal[name, k, m] for k in labels] for m in names])
    np.testing.assert_allclose(cube[0], expected, rtol=0.0, atol=1.0e-3)
    results = []
    for draw, (r, sd) in enumerate(DRAWS):
        sub = cube[draw]
        average = sub.mean(1)
        candidates = sub[: len(static)]
        best = int(average[: len(static), 0].argmin())
        per_motion = candidates[candidates[:, :, 0].argmin(0), np.arange(len(labels))]
        variants = {
            "best_static": average[best],
            "clip_static": per_motion.mean(0),
            **{n: average[index[n]] for n in names[len(static) :]},
            **{b + "_selected": average[index[b + "_" + choice[b]]] for b in BASES},
        }
        for mode, z in variants.items():
            results.append(
                {
                    "object": name,
                    "draw": r,
                    "sd_mm": sd,
                    "method": mode,
                    "oracle_choice": static[best] if mode == "best_static" else "",
                    "mm": float(z[0]),
                    "motion_mm": float(z[1]),
                }
            )
    return count, results


def summarize(report):
    roster = verify()
    prior = read(REFERENCE / "receipts.json")
    audit = read(report / "measurements.json")
    scores = report / "scores.csv.gz"
    if (
        digest(scores) != audit["archive"]
        or set(audit["replay"]) != set(NAMES)
        or audit["plan"]
        != {
            "code": fingerprint(),
            "seed": SEED,
            "levels_mm": list(LEVELS),
            "smoke": False,
            "post_hoc": True,
            "repeats": REPEATS,
        }
    ):
        raise ValueError("Changed inventory")
    same = reference()
    rows = []
    count = 0
    with gzip.open(scores, "rt", newline="") as f:
        if f.readline() != COLUMNS:
            raise ValueError("Wrong archive header")
        inventory = itertools.groupby(csv.reader(f), key=lambda r: r[0])
        for subject, (name, group) in zip(NAMES, inventory, strict=True):
            if subject != name:
                raise ValueError("Unexpected specimen ordering")
            n, values = one(name, roster, prior, audit["replay"][name], group, same)
            count += n
            rows.extend(values)
    if count != 319200:
        raise ValueError("Wrong comparison size")
    by = {
        (r["object"], r["draw"], r["sd_mm"], r["method"]): [r[k] for k in MEASURES]
        for r in rows
    }
    costs = {
        k: sum(s[k] for s in audit["replay"].values())
        for k in ("calibration_cpu_s", "replay_cpu_s")
    }
    means = []
    objects = []
    rng = np.random.default_rng(291121)
    samples = rng.integers(0, len(NAMES), size=(10000, len(NAMES)))

    def values(m, d):
        return np.array([[by[g, r, s, m] for r, s in DRAWS if s == d] for g in NAMES])

    for level in [0, *LEVELS]:
        cycle = values("revision_cycle", level)
        for method in sorted({r["method"] for r in rows}):
            full = values(method, level)
            dif = (full - cycle).mean(1)
            avg = full.mean(1)
            interval = np.quantile(dif[samples, 0].mean(1), [0.025, 0.975])
            for g, v in zip(NAMES, avg, strict=True):
                objects.append(
                    {
                        "object": g,
                        "sd_mm": level,
                        "method": method,
                        "mm": v[0],
                        "motion_mm": v[1],
                    }
                )
            means.append(
                {
                    "sd_mm": level,
                    "method": method,
                    "mm": avg[:, 0].mean(),
                    "motion_mm": avg[:, 1].mean(),
                    "cycle_gain_mm": dif[:, 0].mean(),
                    "low": interval[0],
                    "high": interval[1],
                    "cycle_wins": int((dif[:, 0] > 0).sum()),
                    "cycle_response_wins": int((dif[:, 1] > 0).sum()),
                    "draw_min_mm": full.mean(0)[:, 0].min(),
                    "draw_max_mm": full.mean(0)[:, 0].max(),
                }
            )
    return {"draws": rows, "objects": objects, "means": means}, costs


def numbers(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: (f"{v:.8f}" if isinstance(v, float) else v) for k, v in row.items()}
        )
    return stream.getvalue()


def check(report=HERE, create=False):
    tables, cost = summarize(report)
    for key, table in tables.items():
        path = report / (key + ".csv")
        content = numbers(table)
        if create:
            with path.open("x") as f:
                f.write(content)
        elif path.read_text() != content:
            raise ValueError("Changed aggregate " + key)
    print("Matched simulated disturbances, 319200 scores, CPU seconds", cost)
    for r in tables["means"]:
        if r["method"] in ("best_static", "revision_cycle", "revision_burst"):
            print(
                r["sd_mm"],
                r["method"],
                round(r["mm"], 5),
                round(r["motion_mm"], 5),
                r["cycle_wins"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path)
    p.add_argument("--report", type=Path)
    opts = p.parse_args()
    if opts.run:
        if not opts.report:
            p.error("Use --report with a new directory")
        pack(opts.run, opts.report)
    check(opts.report or HERE, opts.run is not None)
