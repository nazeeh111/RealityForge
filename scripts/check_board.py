"""Recompute the planar report from public rows, without videos or checkpoints.

This check is deliberately independent of the scoring and gate functions.
It cannot reconstruct an initial pose or certify the timing of a measurement.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from experiments.board import data, decision, model, monitor, strip_score
from forge import strip
from forge.sources import ROOT

COUNTS = {
    "failed",
    "start_failed",
    "tp",
    "fp",
    "tn",
    "fn",
    "near_tp",
    "near_fp",
    "near_tn",
    "near_fn",
}
FOLDER = ROOT / "results/board"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def match(a, b):
    if isinstance(b, dict):
        require(isinstance(a, dict) and set(a) == set(b), f"Columns differ {list(b)}")
        for k, v in b.items():
            match(a[k], v)
    elif isinstance(b, list):
        require(isinstance(a, list) and len(a) == len(b), "Length mismatch")
        for x, y in zip(a, b, strict=True):
            match(x, y)
    elif isinstance(b, float):
        require(
            math.isclose(float(a), b, rel_tol=1.0e-10, abs_tol=1.0e-9),
            f"Mismatch {a} vs {b}",
        )
    else:
        require(a == b, f"Mismatch {a} vs {b}")


def table(path):
    with path.open(newline="") as f:
        out = list(csv.DictReader(f))
    require(bool(out), f"Empty {path.name}")
    return out


def load(path):
    return json.loads(path.read_text())


def indexed(rows, *labels):
    result = {tuple(r[k] for k in labels): r for r in rows}
    require(len(rows) == len(result), "Repeated measurement cell")
    return result


def avg(x):
    return statistics.fmean(x)


def groups(names):
    dates = sorted({k[:8] for k in names})
    return {
        **{d: [k for k in names if k.startswith(d)] for d in dates},
        "all": names,
        **(
            {"later": [k for k in names if not k.startswith("20261021")]}
            if len(dates) > 1
            else {}
        ),
    }


def check_motion(r, n):
    total = 6 * (n - 2)
    require(r["failed"] in ("0", "1"), "Invalid failure flag")
    for prefix, rate in [("", "cross_error"), ("near_", "gap_error")]:
        vals = {s: int(r[prefix + s]) for s in ("tp", "fp", "fn", "tn")}
        require(
            min(vals.values()) >= 0 and sum(vals.values()) == total,
            "Inconsistent proximity support",
        )
        match(r[rate], (vals["fp"] + vals["fn"]) / total)
    match(r["mm"], avg(float(r[f"wire{i}_mm"]) for i in range(4)))
    if r["failed"] == "1":
        require(float(r["mm"]) == 1000.0, "Failed rollout lost penalty")


def check_replay(rows, names, info, *, sample=False):
    """Check all date sentinels even if more expensive replays are included."""
    sentinels = {v[0] for g, v in groups(names).items() if g.isdigit()}
    expected = sentinels if sample else set(names)
    require(
        len(rows) == len(expected) and {r["record"] for r in rows} == expected,
        "Wrong MuJoCo cases",
    )
    extra = ("endpoint_mm", "peak_endpoint_mm", "simulated_z_range_m")
    fields = {
        "record",
        "sentinel",
        "status",
        "child_s",
        "cpu_s",
        "wall_s",
        *extra,
        "failed",
        "mm",
        "core_mm",
        "tail_mm",
        "last_mm",
        "p95_mm",
        "peak_mm",
        "delta_mm",
        "edge_mm",
        "angle_deg",
        "spread_mm",
        "max_gain",
        "pair_mm",
        "pair_regret_mm",
        "gap_error",
        "miss",
        "cross_error",
        *(COUNTS - {"start_failed"}),
        *(f"wire{j}_mm" for j in range(4)),
    }
    for r in rows:
        require(set(r) == fields, "Incomplete replay fields")
        key = r["record"]
        require(r["sentinel"] == str(int(key in sentinels)), "Wrong date sentinel")
        status = int(r["status"])
        require(status in (0, 6, 8) or 32 <= status < 64, "Invalid driver status")
        require((status != 0) == (r["failed"] == "1"), "Simulation status")
        check_motion(r, int(info[key,]["n"]))
        for field, value in r.items():
            if field == "record":
                continue
            if status and field in extra:
                require(value == "", "Unavailable geometry on failed replay")
                continue
            require(
                value and math.isfinite(float(value)) and float(value) >= 0.0,
                f"Invalid replay {field}",
            )
        require(0 <= float(r["miss"]) <= 1, "Invalid view miss rate")
        require(0 <= float(r["angle_deg"]) <= 180, "Invalid edge angle")
        for name in ("mm", "core_mm", "tail_mm", "last_mm", "p95_mm"):
            require(float(r[name]) <= float(r["peak_mm"]), "Invalid peak error")
        if not status:
            require(
                float(r["peak_endpoint_mm"]) >= float(r["endpoint_mm"]),
                "Invalid peak endpoint discrepancy",
            )
        else:
            require(
                float(r["miss"])
                == float(r["cross_error"])
                == float(r["gap_error"])
                == 1.0,
                "Failed replay lost decision penalty",
            )


def valid_rows(rows, means, identities, methods, info):
    q = indexed(rows, "record", "method")
    sets = groups(identities)
    require(
        set(q) == {(k, m) for k in identities for m in methods},
        "Missing, extra or substituted trial",
    )
    for (k, _), r in q.items():
        check_motion(r, int(info[k,]["n"]))
        if "remote_points" in r:
            require(0 <= int(r["remote_points"]) <= 36, "Wrong remote mask")
            require(
                bool(r["remote_mm"]) == (int(r["remote_points"]) > 0),
                "Wrong remote validity",
            )
        if r.get("start_failed") == "1":
            require(
                float(r["start_mm"]) == 1000.0, "Failed initialization lost penalty"
            )
        for s, v in r.items():
            if s not in ("record", "method") and v:
                require(math.isfinite(float(v)), f"Nonfinite statistic {s}")
    tab = indexed(means, "group", "method")
    require(
        set(tab) == {(g, m) for g in sets for m in methods}, "Incomplete group summary"
    )
    for (group, method), r in tab.items():
        selected = [q[k, method] for k in sets[group]]
        require(int(r["takes"]) == len(selected), "Wrong denominator")
        for field, observed in r.items():
            if field in ("group", "method", "takes"):
                continue
            if field == "remote_takes":
                require(
                    int(observed) == sum(1 for s in selected if s["remote_mm"]),
                    "Remote denominator",
                )
                continue
            cells = [float(s[field]) for s in selected if s.get(field)]
            require(bool(observed) == bool(cells), "Inconsistent empty statistic")
            if cells:
                expected = math.fsum(cells) if field in COUNTS else avg(cells)
                match(observed, float(expected))
    return q


def gates(q, questions, verdict, names, info, dev):
    sets = groups(names)
    require(set(questions) == set(verdict), "Decision list changed")
    for name, (method, controls, metric) in questions.items():

        def val(tag, k, x=metric):
            return float(q[k, tag][x])

        rank = sorted((avg(val(r, k) for k in names), r) for r in controls)
        cost, best = rank[0]
        proposal = avg(val(method, k) for k in names)
        diffs = {k: val(best, k) - val(method, k) for k in names}
        saving = avg(diffs.values())
        group = {d: avg(diffs[k] for k in ids) for d, ids in sets.items()}
        days = sum(v > 0 for d, v in group.items() if d.isdigit())
        wins = sum(v > 0 for v in diffs.values())
        fails = sum(
            int(
                q[k, method][
                    "start_failed" if metric in {"start_mm", "visible_mm"} else "failed"
                ]
            )
            for k in names
        )
        response = "unread_change_mm" if metric == "unread_mm" else "delta_mm"
        incr = avg(val(method, k, response) - val(best, k, response) for k in names)
        edges = avg(val(method, k, "edge_mm") - val(best, k, "edge_mm") for k in names)
        tests = {
            "absolute": saving >= ({"miss": 0.05, "unread_mm": 0.5}.get(metric, 1.0)),
            "relative": cost > 0 and proposal <= 0.90 * cost,
            "finite": fails == 0,
            "wins": wins >= 16,
            "dates": days >= 2,
            "later": group.get("later", 0) > 0,
        }
        if metric in ("mm", "unread_mm"):
            tests["response"] = incr <= 0.25
            tests["edges"] = edges <= 0.5
        extra = {}
        if name in ("switching", "corrected_switching"):
            changed = sum(int(info[k,]["cam_between"]) > 0 for k in names)
            tests["law_change"] = changed >= 16
            extra["clips_changing_law"] = changed
        match(
            verdict[name],
            {
                "candidate": method,
                "rival": best,
                "candidate_mean": proposal,
                "rival_mean": cost,
                "saving": saving,
                "fraction": saving / cost if cost else None,
                "metric": metric,
                "count": len(controls),
                "wins": wins,
                "date_wins": days,
                "failures": fails,
                "median_saving": statistics.median(diffs.values()),
                "range": [min(diffs.values()), max(diffs.values())],
                "response_penalty_mm": incr,
                "edge_penalty_mm": edges,
                "by_group": group,
                "checks": tests,
                "pass": None if dev else all(tests.values()),
                **extra,
            },
        )


def starts(q, verdict, names, dev):
    def costs(k, field):
        return float(q[k, "joint"][field]) - float(q[k, "cam_paired"][field])

    diff = [costs(k, "mm") for k in names]
    ref = avg(float(q[k, "cam_paired"]["mm"]) for k in names)
    group = {g: avg(costs(k, "mm") for k in ids) for g, ids in groups(names).items()}
    ordered = sorted(diff)
    i, r = divmod((len(names) - 1) * 9, 10)
    p = (ordered[i] * (10 - r) + ordered[i + 1] * r) / 10.0
    tests = {
        "mean": avg(diff) <= 1.0,
        "relative": avg(diff) <= 0.15 * ref,
        "tail": p <= 3.0,
        "every_date": max(group.values()) <= 2.0,
        "one_second": avg(costs(k, "delta_mm") for k in names) <= 0.25,
        "edges": avg(costs(k, "edge_mm") for k in names) <= 0.5,
        "retained": all(
            q[k, s]["failed"] == "0" for k in names for s in ("cam_paired", "joint")
        ),
    }
    match(
        verdict,
        {
            "reference": "cam_paired",
            "reconstruction": "joint",
            "reference_mm": ref,
            "reconstruction_mm": ref + avg(diff),
            "cost_mm": avg(diff),
            "p90_cost_mm": p,
            "worst_cost_mm": max(diff),
            "by_group_mm": group,
            "checks": tests,
            "pass": None if dev else all(tests.values()),
        },
    )


def check(folder=FOLDER, dev=False):
    receipt = load(folder / "receipt.json")
    require(
        receipt["dev"] is dev and receipt["includes_raw_data"] is False,
        "Wrong report mode",
    )
    require(receipt["methods"] == data.fingerprint(), "Unregistered methods")
    if not dev:
        require(data.fingerprint() == load(data.LOCK), "Study lock changed")
    names = data.names(dev)[1]
    require(
        set(receipt["seals"])
        == {
            "observations",
            "routes",
            "answers",
            "predictions",
            "references",
            "monitored",
        },
        "Missing manifest receipt",
    )
    require(
        all(
            len(s) == 64 and all(c in "abcdef0123456789" for c in s)
            for s in receipt["seals"].values()
        ),
        "Invalid SHA-256",
    )
    info = indexed(table(folder / "diagnostics.csv"), "record")
    require(
        sorted(s[0] for s in info) == names and receipt["trials"] == len(names),
        "Trial inventory discrepancy",
    )
    nframes = sum(int(r["n"]) - 2 for r in info.values())
    require(receipt["frames"] == nframes, "Frame count")
    threshold = statistics.median(receipt["calibration_distance_mm"])
    match(receipt["median_threshold_mm"], float(threshold))
    for key in names:
        r = info[key,]
        require(
            int(r["far_path"]) == int(float(r["path_mm"]) > threshold),
            "Incorrect path support flag",
        )
        for a in ("cam", "xy"):
            switches = sum(int(r[f"{a}_wire{c}_between"]) for c in range(4))
            within = sum(int(r[f"{a}_wire{c}_within"]) for c in range(4))
            require(
                switches == int(r[f"{a}_between"])
                and switches + within == int(r[f"{a}_switches"]),
                "Invalid transition counts",
            )
    ordinary = {
        *model.RIVALS,
        *model.SPECIAL,
        *(
            "mean",
            "median",
            "mean_fit",
            "median_fit",
            "bank",
            "pixels",
            "pixels_fit",
            "independent",
            "joint",
            "average",
            "selected",
            "fixed",
        ),
    }
    require(
        len(ordinary) == 99
        and len(model.RIVALS) == 71
        and receipt["forecast_methods"] == 87
        and receipt["image_methods"] == 12,
        "Method count",
    )
    q = valid_rows(
        table(folder / "takes.csv"), table(folder / "means.csv"), names, ordinary, info
    )
    gates(q, decision.QUESTIONS, load(folder / "decision.json"), names, info, dev)
    starts(q, load(folder / "initialization.json"), names, dev)
    views = indexed(table(folder / "appearance.csv"), "record", "mode", "method")
    require(len(views) == 7 * len(names), "Appearance coverage")
    angles = indexed(table(folder / "fixture_quality.csv"), "record", "fixture")
    require(len(angles) == 5 * len(names), "Missing fixture status")
    scans = load(folder / "scan_decision.json")
    readings = indexed(table(folder / "readings.csv"), "record", "mode", "policy")
    for mode in ("camera", "reconstruction"):
        schemes = strip.SCHEMES if mode == "camera" else monitor.ROUTE
        methods = {
            *(p + n for p in monitor.PREFIXES for n in schemes),
            "prior",
            *("ideal_" + n for n in monitor.HELD),
        }
        require(
            len(methods) == (93 if mode == "camera" else 73), "Optical method count"
        )
        raw = valid_rows(
            table(folder / f"scan_{mode}.csv"),
            table(folder / f"scan_{mode}_means.csv"),
            names,
            methods,
            info,
        )
        gates(
            raw,
            strip_score.QUESTIONS if mode == "camera" else strip_score.RECON,
            scans[mode],
            names,
            info,
            dev,
        )
        for k in names:
            prior = q[k, "cam_paired" if mode == "camera" else "joint"]
            for field in ["mm", "miss", "edge_mm", "delta_mm", "core_mm"]:
                match(raw[k, "prior"][field], float(prior[field]))
            require(
                len({raw[k, m]["remote_points"] for m in methods}) == 1,
                "Inconsistent remote mask",
            )
            for name in schemes:
                v = readings[k, mode, name]
                total = int(info[k,]["n"]) - 3
                actual = int(v["attempts"])
                require(
                    actual == (total if name != "batch" else total // 12 * 12),
                    "Measurement budget",
                )
                require(
                    int(v["peak_attempts"]) <= (1 if name != "batch" else 12),
                    "Instantaneous capacity",
                )
                require(
                    sum(int(v[s]) for s in ("absent", "multiple", "unique"))
                    == int(v["returned"])
                    <= actual,
                    "Reporting coverage",
                )
    costs = table(folder / "costs.csv")
    require(
        all(
            math.isfinite(float(r[k])) and float(r[k]) >= 0.0
            for r in costs
            for k in ("wall_s", "cpu_s", "child_s")
        ),
        "Invalid resource bill",
    )
    for filename in ("sample.csv", "table.csv"):
        path = folder / filename
        if folder == FOLDER and not dev and filename == "table.csv":
            require(path.is_file(), "Released MuJoCo table missing")
        if path.exists():
            check_replay(table(path), names, info, sample=filename == "sample.csv")
    print(
        "Planar audit",
        len(names),
        "complete recordings",
        nframes,
        "scored ticks",
        len(q),
        "ordinary cells",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=FOLDER)
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    check(args.report, args.development)
