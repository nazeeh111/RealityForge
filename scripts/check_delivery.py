"""Check every score, time label and comparison in the simulated delivery audit."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import itertools
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from experiments.sweep.roster import NAMES, verify
from forge.sources import DEFAULT, ROOT
from scripts.check_board import indexed, match, require, table

RESULT = ROOT / "results/exploratory/delivery"
OLD = ROOT / "results/sweep"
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
ALWAYS = ("zero", "harmonic", "advance", "restricted")
STATS = (
    "mm",
    "response_mm",
    "late_mm",
    "edge_mm",
    "peak_mm",
    "trigger_mm",
    "target_mm",
)
MAIN = (
    "receipt.json",
    "objects.csv",
    "means.csv",
    "timing.csv",
    "events.csv",
    "sequences.csv",
)
EXTRA = ("site_receipt.json", "site_costs.csv", "sites.csv")


def pack(first, second, out, inventory):
    """Keep large score tables compressed. Include no coordinates or fitted data."""
    if not out.resolve().is_relative_to(DEFAULT.resolve()):
        raise ValueError("Build the summary under work/ first")
    out.mkdir(parents=True)
    for folder, names in [(first, MAIN), (second, EXTRA)]:
        for name in names:
            raw = (folder / name).read_bytes()
            if name in ("sequences.csv", "sites.csv"):
                name += ".gz"
                raw = gzip.compress(raw, compresslevel=9, mtime=0)
            elif name.endswith(".csv"):
                raw = raw.replace(b"\r\n", b"\n")
            with (out / name).open("xb") as f:
                f.write(raw)
    result = audit(out, inventory)
    with (out / "summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")


def compressed(path):
    with gzip.open(path, "rb") as f:
        raw = f.read(5_000_001)
    require(len(raw) <= 5_000_000, "Bad score archive")
    return list(csv.DictReader(io.StringIO(raw.decode())))


def events(case, name, key, k):
    # Recreate latency and packet loss without reading any position.
    rng = np.random.default_rng([31519, NAMES.index(name), int(key)])
    rng.standard_normal((497, 3))
    u = rng.random(497)
    j = np.arange(497)
    arrives = j + 3
    use = np.ones(497, dtype=bool)
    if case.startswith("jitter"):
        arrives += rng.integers(0, 5, 497)
        use = (u >= 0.2) & (arrives < 500)
    elif case.startswith("loss"):
        use = u >= int(case[4:]) / 100.0
    elif case == "outage":
        use = (j % 120) < 70
    elif case == "one_site":
        use = (j % k) != 1
    origin = j + 2
    lag = k * np.array([0, 1, 3, 8])[:, None] + 1 + np.arange(k)
    ticks = origin[:, None] + lag.ravel()
    scheduled = ticks < 500
    accessible = (ticks >= arrives[:, None]) & use[:, None] & scheduled
    raw = np.bincount(ticks[scheduled], minlength=500)
    used = np.bincount(ticks[accessible], minlength=500)
    return {
        "scheduled": 497,
        "delivered": int(use.sum()),
        "lost": int((~use).sum()),
        "delayed": int(np.count_nonzero(use & (arrives > origin + 1))),
        "expired": 0,
        "used_packets": int(accessible.any(1).sum()),
        "partial_ticks": int(((used > 0) & (used < raw)).sum()),
        "grips_only_ticks": int((used[2:] == 0).sum()),
        "first_tick_with_data": int(np.flatnonzero(used)[0]),
    }


def num(row):
    r = np.array([float(row[k]) for k in STATS])
    require(
        np.isfinite(r).all() and r.min() >= 0 and r[4] + 1e-8 >= max(r[0], r[2], r[6]),
        "Invalid score",
    )
    return r


def result_vector(x):
    return dict(zip(STATS, x.tolist(), strict=True))


def comparison(block, draws):
    curve = block["restricted"][:, 0]
    rivals = sorted(set(block) - {"restricted"})
    delta = np.stack([block[k][:, 0] - curve for k in rivals], axis=1)
    j = int(delta.mean(0).argmin())
    return {
        "best": rivals[j],
        "difference_mm": float(delta[:, j].mean()),
        "wins": int((delta[:, j] > 1.0e-9).sum()),
        "interval": np.quantile((draws @ delta).min(1), [0.025, 0.975]).tolist(),
    }


def costs(file, phases, clips):
    rows = indexed(table(file), "object", "phase")
    require(set(rows) == set(itertools.product(NAMES, phases)), "Timing inventory")
    out = {}
    for phase, count in phases.items():
        total = 0.0
        for name in NAMES:
            r = rows[name, phase]
            n = len(clips[name])
            require(
                int(r["calls"]) == (1 if count == 0 else n * count)
                and all(0 <= float(r[f]) < math.inf for f in ("cpu_s", "wall_s")),
                "Invalid cost",
            )
            total += float(r["cpu_s"])
        out[phase] = total
    return out


def audit(path, inventory=None):
    receipt = read(path / "receipt.json")
    proof = read(path / "site_receipt.json")
    source = read(OLD / "receipts.json")
    require(
        receipt["scope"]
        == "Recorded trajectories, synthetic delivery disturbances, post hoc"
        and receipt["study"] == digest(OLD / "decision.json")
        and receipt["input"]
        == (inventory if inventory is not None else source["seal"]["prepared"])
        and receipt["code"]
        == {
            v: digest(ROOT / v)
            for v in (
                "experiments/sweep/lock.json",
                "forge/readout.py",
                "scripts/delivery_stress.py",
                "forge/delivery.py",
            )
        }
        and proof
        == {
            "delivery": digest(ROOT / "forge/delivery.py"),
            "inventory": receipt["input"],
            "procedure": digest(ROOT / "scripts/lost_site.py"),
        },
        "Changed comparison source",
    )
    registry = verify()
    clips = {k: [f"{j:03d}" for j in range(len(registry[k]["targets"]))] for k in NAMES}
    roster = {(k, t) for k in NAMES for t in clips[k]}
    sites = {k: source["input"][k]["sites"] for k in NAMES}
    original = indexed(
        [
            r
            for r in table(OLD / "sequences.csv")
            if r["method"] in ("revision_cycle", "revision_open")
        ],
        "object",
        "clip",
        "method",
    )
    rows = indexed(
        compressed(path / "sequences.csv.gz"), "object", "clip", "case", "rule"
    )
    log = indexed(table(path / "events.csv"), "object", "clip", "case")
    objs = indexed(table(path / "objects.csv"), "object", "case", "rule")
    summary = indexed(table(path / "means.csv"), "case", "rule")
    other = indexed(compressed(path / "sites.csv.gz"), "object", "clip", "slot", "rule")
    require(
        set(rows) == {(n, k, c, r) for n, k in roster for c in SCENES for r in RULES}
        and set(log) == {(n, k, c) for n, k in roster for c in SCENES}
        and set(objs) == set(itertools.product(NAMES, SCENES, RULES))
        and set(summary) == set(itertools.product(SCENES, RULES))
        and set(other)
        == {
            (n, k, str(j), r)
            for n, k in roster
            for j in range(len(sites[n]))
            for r in ALWAYS
        },
        "Different score roster",
    )
    n = len(NAMES)
    draws = np.random.default_rng(890415).multinomial(n, [1 / n] * n, 20000) / n
    tests = {}
    status = {}
    for case in SCENES:
        total = {}
        for name, key in sorted(roster):
            event = events(case, name, key, len(sites[name]))
            for f, x in event.items():
                require(int(log[name, key, case][f]) == x, "Packet history disagrees")
                if f != "first_tick_with_data":
                    total[f] = total.get(f, 0) + x
            a = num(rows[name, key, case, "grips"])
            np.testing.assert_allclose(
                a, num(original[name, key, "revision_open"]), atol=1.0e-3, rtol=0
            )
            if case == "complete":
                b = num(rows[name, key, case, "restricted"])
                for mode in ("zero", "interpolate", "hold"):
                    np.testing.assert_allclose(
                        b, num(rows[name, key, case, mode]), atol=1.0e-9
                    )
                # Different projection only at the no-information tick 2.
                old = num(original[name, key, "revision_cycle"])
                np.testing.assert_allclose(b[[2, 5]], old[[2, 5]], atol=0.001, rtol=0)
        status[case] = total
        curve = {}
        for rule in RULES:
            seq = []
            for name in NAMES:
                w = np.mean(
                    [num(rows[name, j, case, rule]) for j in clips[name]], axis=0
                )
                np.testing.assert_allclose(
                    num(objs[name, case, rule]), w, rtol=0, atol=1.0e-9
                )
                seq.append(w)
            curve[rule] = np.stack(seq)
            np.testing.assert_allclose(
                num(summary[case, rule]), curve[rule].mean(0), rtol=0, atol=1.0e-9
            )
        tests[case] = comparison(curve, draws)
    worst = 0.0
    site_block = {}
    per_subject = {}
    for rule in ALWAYS:
        seq = []
        for name in NAMES:
            loss = []
            for j, k in enumerate(sites[name]):
                cells = []
                for clip in clips[name]:
                    r = other[name, clip, str(j), rule]
                    require(
                        int(r["id"]) == k and 0 <= float(r["after_max_m"]) <= 1.0e-9,
                        "Bad site or replay",
                    )
                    worst = max(worst, float(r["after_max_m"]))
                    if j == 1 and rule in ("restricted", "zero"):
                        np.testing.assert_allclose(
                            num(r),
                            num(rows[name, clip, "one_site", rule]),
                            atol=1.0e-9,
                            rtol=0,
                        )
                    cells.append(num(r))
                loss.append(np.mean(cells, 0))
            seq.append(np.mean(loss, 0))
            per_subject.setdefault(name, {})[rule] = result_vector(seq[-1])
        site_block[rule] = np.stack(seq)
    return {
        "cases": len(rows),
        "site_cases": len(other),
        "sites": sum(map(len, sites.values())),
        "purpose": "Post hoc. Recorded actions and artificial delivery faults.",
        "comparison": tests,
        "site_means": {k: result_vector(v.mean(0)) for k, v in site_block.items()},
        "site_objects": per_subject,
        "site_control": comparison(site_block, draws),
        "harmonic_only": comparison(
            {k: site_block[k] for k in ("harmonic", "restricted")}, draws
        ),
        "after_warmup_max_m": worst,
        "arrivals": status,
        "cpu_s": costs(
            path / "timing.csv",
            {
                "prepare": 0,
                "mechanical_fit": 0,
                "fit": 0,
                "precision": 0,
                "rollout": 1,
                "estimators": 7,
                "score": 1,
            },
            clips,
        ),
        "site_cpu_s": costs(
            path / "site_costs.csv",
            {
                "calibration": 0,
                "common": 0,
                "advance": 0,
                "base": 1,
                "replay": 1,
                "score": 1,
            },
            clips,
        ),
    }


def check(path=RESULT, inventory=None):
    r = audit(path, inventory)
    match(read(path / "summary.json"), r)
    print(
        "Timed delivery",
        r["cases"],
        "scores and",
        r["site_cases"],
        "scores under permanent marker loss",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--assemble", type=Path, help="New folder under work/ for the reviewed tables"
    )
    cli.add_argument("--source", type=Path, default=DEFAULT / "arrival-audit/summary")
    cli.add_argument("--sites", type=Path, default=DEFAULT / "missing-sites/summary")
    cli.add_argument(
        "--prepared",
        type=Path,
        default=DEFAULT / "sweep/prepared.json",
        help="Local preparation receipt for a newly assembled run",
    )
    args = cli.parse_args()
    if args.assemble:
        inventory = digest(args.prepared)
        pack(args.source, args.sites, args.assemble, inventory)
        check(args.assemble, inventory)
    else:
        check()
