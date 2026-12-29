"""Independently rebuild the published video decisions from per-take statistics.

No camera frames, simulator, model weights or local calibration required.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

from experiments.board import data
from experiments.video import run, score
from forge.sources import ROOT
from scripts.check_board import (
    avg,
    gates,
    indexed,
    load,
    match,
    require,
    starts,
    table,
    valid_rows,
)


def comparison(q, a, b, record, names, dev, masked=False):
    """Recompute the published parity claim on the correct observation mask."""
    r = dict(record)
    require(r.pop("metric") == ("unread_mm" if masked else "mm"), "Wrong mask")
    require(r["reference"] == b and r["reconstruction"] == a, "Wrong arms")
    r.update(reference="cam_paired", reconstruction="joint")
    pairs = {}
    for key in names:
        for name, alias in ((a, "joint"), (b, "cam_paired")):
            v = dict(q[key, name])
            if masked:
                v.update(mm=v["unread_mm"], delta_mm=v["unread_change_mm"])
            pairs[key, alias] = v
    starts(pairs, r, names, dev)


def check(folder=ROOT / "results/video", dev=False, board=None):
    meta = load(folder / "receipt.json")
    names = data.names(dev)[1]
    require(meta["dev"] is dev and meta["trials"] == len(names), "Wrong study")
    require(meta["methods"] == run.fingerprint(), "Methods changed")
    if not dev:
        require(
            meta["methods"] == load(run.LOCK) and data.fingerprint() == load(data.LOCK),
            "Lock changed",
        )
    for name in ("issued", "prior", "sensing"):
        require(re.fullmatch("[0-9a-f]{64}", meta[name]), "Malformed digest")
    info = indexed(table(folder / "instruments.csv"), "record")
    require(sorted(k for (k,) in info) == names, "Wrong test groups")
    require(
        sum(int(x["frames"]) - 2 for x in info.values()) == meta["frames"],
        "Frame count",
    )
    require(
        [k for k in names if info[k,]["failed"] == "1"] == meta["failed"],
        "Unreported opening failures",
    )
    timing = indexed(table(folder / "costs.csv"), "record", "phase")
    phases = {("all", "archive")}
    for k in names:
        t = info[k,]
        frame = int(t["frames"])
        require(frame >= run.MIN and t["failed"] in ("0", "1"), "Clock or status")
        phases.add((k, "fixtures"))
        if t["failed"] == "0":
            phases.update(
                (k, v) for v in ("scan", "identify", "reconstruct_predict", "audit")
            )
            require(
                0 <= int(t["received"]) <= int(t["attempts"])
                and int(t["attempts"]) in (0, frame - 3),
                "Sensor budget",
            )
            require(
                -1 <= int(t["query_site"]) < 12
                and int(t["active_return"]) in (0, 1)
                and int(t["fixed_return"]) in (0, 1),
                "Probe budget",
            )
            require(1 <= float(t["models"]) <= 24 + 1e-10, "Invalid portfolio")
        else:
            require(float(t["mean_mm"]) == 1000.0, "An opening failure was dropped")
        bad, flagged, hit = [int(t[x]) for x in ("bad", "flagged", "flagged_bad")]
        require(
            0 <= hit <= min(bad, flagged)
            and bad + flagged - hit <= frame * 5
            and 0 <= int(t["over20"]) <= bad,
            "Invalid detection counts",
        )
        require(
            0 <= float(t["p95_mm"]) <= float(t["peak_mm"])
            and 0 <= float(t["mean_mm"]) <= float(t["peak_mm"]),
            "Invalid tracking error",
        )
    require(set(timing) == phases, "Missing measurement costs")
    require(
        all(
            math.isfinite(float(r[v])) and float(r[v]) >= 0.0
            for r in timing.values()
            for v in ("wall_s", "child_s", "cpu_s")
        ),
        "Invalid time",
    )
    d = load(folder / "decision.json")
    require(
        set(d)
        == {
            "motion",
            "adaptation",
            "registration",
            "no_ends",
            "no_start",
            "no_ends_feedback",
            "all_ends_feedback",
        },
        "Decision set",
    )
    reg = {
        "mean": avg(float(r["mean_mm"]) for r in info.values()) <= 3.0,
        "p95": avg(float(r["p95_mm"]) for r in info.values()) <= 6.0,
        "peak": max(float(r["peak_mm"]) for r in info.values()) <= 30.0,
        "full": not meta["failed"],
    }
    match(
        d["registration"], {"checks": reg, "pass": None if dev else all(reg.values())}
    )
    methods = {*run.RECIPES, *run.SENSED, *score.EXTRA}
    require(
        len(methods) == 30 and len(score.LATER) == 16 and len(run.PATHS) == 37,
        "Recipe set",
    )

    def group(name, controls, rules, start):
        shape = {k: {"n": int(v["frames"]) - start} for k, v in info.items()}
        values = valid_rows(
            table(folder / (name + ".csv")),
            table(folder / (name + "_means.csv")),
            names,
            controls,
            shape,
        )
        gates(values, rules, d[name], names, shape, dev)
        return values

    rows = group("motion", methods, score.FULL, 0)
    group("adaptation", score.LATER, score.WARM, 15)
    comparison(rows, "joint", "known_ends", d["no_ends"], names, dev)
    comparison(rows, "joint", "known_initial", d["no_start"], names, dev)
    comparison(
        rows, "seen_cycle", "known_cycle", d["no_ends_feedback"], names, dev, True
    )
    comparison(rows, "seen_cycle", "known_cycle", d["all_ends_feedback"], names, dev)
    if board:
        ref = load(board / "receipt.json")
        require(
            ref["dev"] is dev
            and meta["prior"] == ref["seals"]["observations"]
            and meta["sensing"] == ref["seals"]["monitored"],
            "Incompatible reference run",
        )
        plain = indexed(table(board / "takes.csv"), "record", "method")
        scan = indexed(table(board / "scan_reconstruction.csv"), "record", "method")
        for k in names:
            for name, v in (
                ("known_ends", plain[k, "joint"]),
                ("known_initial", plain[k, "cam_paired"]),
                ("known_cycle", scan[k, "slow_rod_cycle"]),
            ):
                for key in (
                    "mm",
                    "delta_mm",
                    "edge_mm",
                    "miss",
                    "peak_mm",
                    "pair_regret_mm",
                ):
                    match(rows[k, name][key], float(v[key]))
                if name == "known_cycle":
                    for key in ("unread_mm", "unread_change_mm"):
                        match(rows[k, name][key], float(v[key]))
    print(
        "Video audit",
        len(names),
        "complete recordings",
        meta["frames"],
        "scored ticks",
        len(rows),
        "motion cells",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "results/video")
    parser.add_argument("--board", type=Path)
    args = parser.parse_args()
    check(args.report, args.development, args.board)
