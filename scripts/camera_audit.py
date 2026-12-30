"""Descriptive sensitivity checks and costs for two uses of the same footage."""

from __future__ import annotations

import argparse
import json
import math
from statistics import fmean, median

from forge.sources import ROOT
from scripts.check_board import indexed, load, match, require, table

BASE = ROOT / "results"


def summary(rows):
    def total(key):
        return sum(int(r[key]) for r in rows)

    for r in rows:
        bad, flag, caught, large, n = (
            int(r[k]) for k in ("bad", "flagged", "flagged_bad", "over20", "frames")
        )
        require(
            0 <= caught <= min(flag, bad)
            and 0 <= large <= bad
            and flag + bad - caught <= 5 * n,
            "Impossible fixture counts",
        )
    bad, flag, caught = total("bad"), total("flagged"), total("flagged_bad")
    return {
        "observations": 5 * total("frames"),
        "over5": bad,
        "over20": total("over20"),
        "flagged": flag,
        "caught": caught,
        "precision": caught / flag if flag else None,
        "recall": caught / bad if bad else None,
        "mean_mm": fmean(float(r["mean_mm"]) for r in rows),
        "p95_mm": fmean(float(r["p95_mm"]) for r in rows),
        "peak_mm": max(float(r["peak_mm"]) for r in rows),
    }


def costs(folder):
    t = table(folder / "costs.csv")
    require(
        all(
            math.isfinite(float(row[k])) and float(row[k]) >= 0
            for row in t
            for k in ("cpu_s", "wall_s", "child_s")
        ),
        "Invalid run timing",
    )
    return {
        k: math.fsum(float(r[k]) for r in t) for k in ("cpu_s", "wall_s", "child_s")
    }


def figures(board=BASE / "board", video=BASE / "video"):
    shots = table(video / "instruments.csv")
    by_name = indexed(table(video / "motion.csv"), "record", "method")
    names = sorted(r["record"] for r in shots)
    dates = sorted({k[:8] for k in names})
    checks = {
        d: summary([r for r in shots if d == "all" or r["record"].startswith(d)])
        for d in ("all", *dates)
    }
    deltas = {}
    for name in ("rod", "known_ends", "known_initial"):
        pair = [
            (float(by_name[k, name]["mm"]) - float(by_name[k, "joint"]["mm"]), k)
            for k in names
        ]
        values = [d for d, _ in pair]
        highest = sorted(pair, reverse=True)[:2]
        deltas[name] = {
            "mean": fmean(values),
            "median": median(values),
            "range": [min(values), max(values)],
            "wins": sum(d > 0 for d in values),
            "two_largest": [{"take": k, "mm": d} for d, k in highest],
            "without_two_largest": fmean(sorted(values)[:-2]),
        }
    images = table(board / "appearance.csv")
    appearance = {}
    for mode, key in sorted({(r["mode"], r["method"]) for r in images}):
        t = [r for r in images if r["method"] == key and r["mode"] == mode]
        require(sorted(r["record"] for r in t) == names, "Missing look checks")
        appearance[mode + "_" + key] = {
            q: fmean(float(r[q]) for r in t) for q in ("contrast", "dark_fraction")
        }
    return {
        "instruments": checks,
        "paired_saving_mm": deltas,
        "appearance": appearance,
        "phases": {"board": costs(board), "video": costs(video)},
    }


def check():
    row = figures()
    match(load(BASE / "video/diagnosis.json"), row)
    print("Paired sensitivities and warning counts verified", row["instruments"]["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    if parser.parse_args().show:
        print(json.dumps(figures(), indent=2, allow_nan=False, sort_keys=True))
    else:
        check()
