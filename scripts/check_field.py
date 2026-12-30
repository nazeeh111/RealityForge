"""Verify the post hoc table extension from distributed score rows alone."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from benchmarks.io import digest
from experiments.board import data
from experiments.field import run, score
from forge import recenter
from forge.sources import ROOT
from scripts.check_board import (
    COUNTS,
    avg,
    gates,
    indexed,
    load,
    match,
    require,
    table,
    valid_rows,
)

FRAMES = ("raw", "anchored")
METHODS = (*run.ALL, "baseline", "baseline_cycle")
FOLDER = ROOT / "results/exploratory/field"


def acquisition(lines, names, align):
    rows = indexed(lines, "record", "method")
    require(
        set(rows) == {(k, m) for k in names for m in recenter.POLICIES},
        "Missing policies",
    )
    for (name, policy), r in rows.items():
        attempts = int(align[name,]["frames"]) - 3
        if policy == "batch":
            attempts = 12 * (attempts // 12)
        require(int(r["attempts"]) == attempts, "Bad line budget")
        got = int(r["returned"])
        require(
            0 <= got <= attempts and 0 <= int(r["clipped"]) <= attempts - got,
            "Impossible return counts",
        )
        a, b, c, d = [
            int(r[v]) for v in ("absent", "multiple", "consistent", "other_closer")
        ]
        require(
            min(a, b, c, d) >= 0 and max(a + b, d) + c <= got, "Invalid crossing counts"
        )
        comparable = policy in ("cycle", "open", "normal", "fixed_frame", "free")
        if comparable or r["outside"]:
            require(
                0 <= int(r["recovered"]) <= min(c, int(r["outside"]))
                and int(r["outside"]) == int(rows[name, "open"]["outside"]) <= attempts,
                "Wrong original scan mask",
            )
            require(
                policy != "open" or int(r["recovered"]) == 0,
                "An unchanged ray cannot recover an absent crossing",
            )
        else:
            require(r["recovered"] == "", "Unmatched attempts")


def subset(rows, name):
    return [
        {k: v for k, v in r.items() if k != "frame"} for r in rows if r["frame"] == name
    ]


def check(folder=FOLDER, dev=False, video=ROOT / "results/video"):
    meta = load(folder / "receipt.json")
    names = data.names(dev)[1]
    require(
        meta["exploratory"] is True
        and meta["dev"] is dev
        and meta["pilot"] == list(score.PILOT),
        "Incorrect scope",
    )
    require(
        meta["methods"] == run.fingerprint()
        and meta["score"] == digest(Path(score.__file__)),
        "Extension code changed",
    )
    original = None
    if video:
        require(
            meta["previous"] == load(video / "receipt.json")["issued"],
            "Different movie study",
        )
        original = indexed(table(video / "motion.csv"), "record", "method")
    align = indexed(table(folder / "alignment.csv"), "record")
    require(sorted(k for (k,) in align) == names, "Alignment cases")
    for r in align.values():
        require(
            0 <= int(r["fallback"]) <= 4
            and all(math.isfinite(float(v)) for k, v in r.items() if k != "record"),
            "Invalid fixture summary",
        )
        r["n"] = int(r["frames"])
    acquisition(table(folder / "readings.csv"), names, align)
    clocks = indexed(table(folder / "costs.csv"), "record", "phase")
    require(
        set(clocks)
        == (
            {
                (k, p)
                for k in names
                for p in ("opening", "prediction", "sensors", "audit")
            }
            | {("all", "setup"), ("all", "score")}
        ),
        "Missing costs",
    )
    for r in clocks.values():
        require(
            all(0 <= float(r[v]) < math.inf for v in ("wall_s", "cpu_s", "child_s")),
            "Invalid resource bill",
        )
    estimates = table(folder / "takes.csv")
    means = table(folder / "means.csv")
    decisions = load(folder / "comparisons.json")
    require(
        set(decisions) == set(FRAMES)
        and all(r["frame"] in FRAMES for r in estimates + means),
        "Unexpected alignment",
    )
    tables = {}
    for mode in FRAMES:
        summary = subset(means, mode)
        q = valid_rows(
            subset(estimates, mode),
            [r for r in summary if r["group"] != "outside_pilot"],
            names,
            METHODS,
            align,
        )
        tables[mode] = q
        gates(q, score.QUESTIONS, decisions[mode], names, align, dev)
        outside = indexed(
            [r for r in summary if r["group"] == "outside_pilot"], "method"
        )
        if dev:
            require(not outside, "Exploratory group on pilot")
        else:
            require(
                set(outside) == {(m,) for m in METHODS},
                "Incomplete sensitivity analysis",
            )
            retained = [k for k in names if k not in score.PILOT]
            for (m,), r in outside.items():
                require(int(r["takes"]) == len(retained) == 21, "Wrong subset size")
                for s, v in r.items():
                    if s in ("method", "group", "takes"):
                        continue
                    x = [float(q[k, m][s]) for k in retained]
                    match(v, float(sum(x)) if s in COUNTS else avg(x))
    for (k, m), r in tables["raw"].items():
        shifted = tables["anchored"][k, m]
        for s in (
            "delta_mm",
            "unread_change_mm",
            "edge_mm",
            "angle_deg",
            "spread_mm",
            "max_gain",
            "pair_mm",
            "pair_regret_mm",
        ):
            match(r[s], float(shifted[s]))
        for s in ("mm", "unread_mm", "start_mm"):
            require(
                abs(float(r[s]) - float(shifted[s]))
                <= float(align[k,]["shift_mm"]) + 1e-9,
                "Translation inequality violated",
            )
        if original and m in ("baseline", "baseline_cycle"):
            ref = original[k, "joint" if m == "baseline" else "seen_cycle"]
            for s in (
                "mm",
                "unread_mm",
                "delta_mm",
                "edge_mm",
                "miss",
                "peak_mm",
                "start_mm",
            ):
                match(r[s], float(ref[s]))
    print(
        "Exploratory replay verified", len(names), "recordings", len(estimates), "cells"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=FOLDER)
    cli.add_argument("--development", action="store_true")
    args = cli.parse_args()
    check(
        args.report,
        args.development,
        None if args.development else ROOT / "results/video",
    )
