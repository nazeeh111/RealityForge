"""Rebuild branch-averaged simulator results from numerical summaries."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np

from benchmarks.io import read
from experiments.touch import method, run
from forge.sources import ROOT
from scripts.check_board import indexed, match, require, table

SUPPORTS = ("none", "plane", "ball", "rail")
METHODS = (
    "corrected",
    "empirical",
    "half",
    "shared",
    "mechanics",
    "earlier",
    "earlier_empirical",
    "none",
    "plane",
    "ball",
)
CONSTANTS = tuple(m + "_none" for m in METHODS)
PLANS = tuple(m + "_" + p for m in METHODS for p in ("none", "motion", "task", "blind"))
MOTION = tuple(m + "_" + p for m in METHODS for p in ("bit", "none"))
CHECKS = {
    "one_bit": ("corrected_task", CONSTANTS, 30),
    "decision": (
        "corrected_task",
        tuple(m for m in PLANS if not m.endswith("_none") and m != "corrected_task"),
        30,
    ),
    "distance": ("corrected_task", CONSTANTS, 0),
    "purpose": ("corrected_task", ("corrected_blind",), 30),
    "motion_question": ("corrected_task", ("corrected_motion",), 30),
    "archive": ("corrected_task", ("earlier_task",), 30),
    "archive_motion": ("corrected_bit", ("earlier_bit",), -1),
    "movement": ("corrected_bit", CONSTANTS, -1),
    "response": (
        "corrected_bit",
        tuple(m for m in MOTION if m.endswith("_bit") and m != "corrected_bit"),
        -1,
    ),
    "structure": ("corrected_bit", ("plane_bit", "ball_bit", "none_bit"), -1),
}


def audit_rows(p, m, cases, quality, early):
    require(
        set(p)
        == {
            (k, s, f, r)
            for k in cases
            for s in SUPPORTS
            for f in ("0", "30")
            for r in PLANS
        },
        "Action policy panel incomplete",
    )
    require(
        set(m) == {(k, s, r) for k in cases for s in SUPPORTS for r in MOTION},
        "Motion panel incomplete",
    )
    for (k, h, f, rule), r in p.items():
        require(
            all(
                math.isfinite(float(v))
                for name, v in r.items()
                if name not in ("case", "surface", "rule")
            ),
            "Nonfinite loss",
        )
        require(
            float(r["regret_mm"]) >= -1e-10
            and 0 <= float(r["contact_fraction"]) <= 1.0,
            "Action metric",
        )
        match(
            float(r["target_mm"]) + int(f) * float(r["contact_fraction"]),
            float(r["oracle_mm"]) + float(r["regret_mm"]),
        )
        match(r["oracle_mm"], float(p[k, h, f, "corrected_none"]["oracle_mm"]))
        for label in ("changes", "expected_positive", "forecast_mm"):
            match(r[label], float(p[k, "none", f, rule][label]))
        if rule.endswith("_none"):
            require(
                float(r["changes"]) == float(r["positive"]) == 0.0,
                "No-bit condition used a branch",
            )
        else:
            baseline = p[k, h, f, rule.rsplit("_", 1)[0] + "_none"]
            require(
                float(r["forecast_mm"]) <= float(baseline["forecast_mm"]) + 1e-8,
                "Adding an optional observation increased modeled loss",
            )
    for (k, h, _), r in m.items():
        require(r["fee"] == "-1", "Wrong table for motion-only comparison")
        for key, v in r.items():
            if key not in ("case", "surface", "rule", "fee"):
                require(
                    math.isfinite(float(v)) and float(v) >= 0, "Invalid motion score"
                )
        actual = int(quality[k, h]["early_events" if early else "events"]) / 6
        match(r["events"], actual)
        match(float(r["hits"]) + float(r["miss"]), actual)
        require(
            float(r["false"]) + actual <= 159 + 1e-9 and float(r["brier"]) <= 1.0,
            "Impossible contact count",
        )


def estimate(p, m, cases, group, rule, competitors, fee, quality, early, dev):
    metric = "mm" if fee == -1 else "regret_mm"

    def rows(name, v=metric):
        def f(k, s):
            return m[k, s, name] if fee == -1 else p[k, s, str(fee), name]

        return np.array([np.mean([float(f(k, s)[v]) for s in group]) for k in cases])

    x = rows(rule)
    rivals = sorted(competitors)
    margin = np.column_stack([rows(n) - x for n in rivals])
    winner = min(range(len(rivals)), key=lambda i: margin[:, i].mean())
    y = margin[:, winner]
    rival = rivals[winner]
    lo = hi = None
    counts = {}
    if not dev:
        rng = np.random.default_rng(44711)
        weights = rng.multinomial(24, [1 / 24] * 24, size=20000)
        resampled = weights @ np.asfortranarray(margin) / 24
        lo, hi = np.percentile(resampled.min(axis=1), [2.5, 97.5])
        selected = resampled.argmin(axis=1)
        counts = {r: int((selected == j).sum()) for j, r in enumerate(rivals)}
    freq = int((y > 1.0e-9).sum())
    gap = float(y.mean())
    target = float(x.mean())
    checks = {
        "absolute": gap >= 1.0,
        "relative": gap >= 0.1 * (target + gap),
        "wins": freq >= 16,
        "interval": lo is not None and bool(lo > 0),
        "tracking": all(
            float(quality[k, s]["early_tip_mm" if early else "max_tip_mm"]) <= 5
            for k in cases
            for s in group
        ),
    }
    if not early:
        checks["root"] = all(
            float(quality[k, s]["accel_m_s2"]) <= 0.01 for k in cases for s in group
        )
    if fee == -1:
        for key, tol in (("edge_mm", 0.25), ("change_mm", 0.25), ("brier", 0.02)):
            checks[key] = bool((rows(rule, key) - rows(rival, key)).mean() <= tol)
    return {
        "rule": rule,
        "rival": rival,
        "metric": metric,
        "fee": fee,
        "mean": target,
        "reference": target + gap,
        "gain": gap,
        "case_gain": y.tolist(),
        "wins": freq,
        "checks": checks,
        "interval": [lo, hi],
        "selections": counts,
        "pass": None if dev else all(checks.values()),
    }


def check(folder=ROOT / "results/touch", dev=False):
    r = read(folder / "receipt.json")
    cases = [f"{k:03d}" for k in range(1 if dev else 24)]
    require(
        r["development"] is dev
        and r["count"] == len(cases)
        and len(r["archive"]) == 72,
        "Wrong cohort",
    )
    require(
        r["methods"] == run.fingerprints() and (dev or r["methods"] == read(run.LOCK)),
        "Method freeze changed",
    )
    require(
        all(
            re.fullmatch("[0-9a-f]{64}", s)
            for s in [*r["archive"], r["issued"], r["outcomes"]]
        ),
        "Incomplete receipts",
    )
    require(
        set(method.MODES) == set(METHODS)
        and r["tasks"] == len(cases) * 4 * 36 * len(PLANS)
        and r["trajectories"] == len(cases) * 4 * 6 * len(MOTION),
        "Wrong case counts",
    )
    quality = indexed(table(folder / "quality.csv"), "case", "surface")
    require(
        set(quality) == {(k, h) for k in cases for h in SUPPORTS},
        "Missing physical checks",
    )
    for (k, h), a in quality.items():
        require(
            all(
                0 <= float(v) < math.inf
                for key, v in a.items()
                if key not in ("case", "surface")
            )
            and float(a["event_flip"]) <= 1.0,
            "Invalid reference diagnostics",
        )
        if h == "none":
            require(
                float(a["force_N"]) == int(a["events"]) == int(a["early_events"]) == 0,
                "Contact in empty space",
            )
    timing = indexed(table(folder / "timing.csv"), "case", "surface", "phase")
    require(
        set(timing)
        == {(k, h, mode) for k, h in quality for mode in ("driven", "earlier")}
        | {(k, "all", "forecast") for k in cases}
        | {("all", "all", n) for n in ("prepare", "fit", "score_and_replay")}
        | {
            (f"training-{i:03d}", h, phase)
            for i in range(12)
            for h in SUPPORTS[:3]
            for phase in ("matched_generation", "earlier_generation")
        },
        "Incomplete cost table",
    )
    require(
        all(
            0 <= float(row[key]) < math.inf
            for row in timing.values()
            for key in ("cpu_s", "child_s", "wall_s")
        ),
        "Bad timing",
    )
    prior = indexed(table(folder / "prior.csv"), "case")
    require(
        sorted(k for (k,) in prior) == cases
        and all(
            0 <= float(v[name]) <= 1
            for v in prior.values()
            for name in (
                "corrected",
                "shared",
                "empirical",
                "half",
                "earlier",
                "earlier_empirical",
            )
        ),
        "Missing prior diagnostic",
    )
    results = {}
    for arm in ("driven", "earlier"):
        old = arm == "earlier"
        prefix = "earlier_" if old else ""
        p = indexed(
            table(folder / (prefix + "plans.csv")), "case", "surface", "fee", "rule"
        )
        m = indexed(table(folder / (prefix + "motion.csv")), "case", "surface", "rule")
        audit_rows(p, m, cases, quality, old)
        results[arm] = {}
        for title, group in (("known", SUPPORTS[:3]), ("rail", SUPPORTS[-1:])):
            results[arm][title] = {
                q: estimate(p, m, cases, group, *v, quality, old, dev)
                for q, v in CHECKS.items()
            }
    match(read(folder / "verdict.json"), results)
    print(
        "Probe audit",
        len(cases),
        "specimens",
        r["tasks"],
        "decisions per drive convention",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=ROOT / "results/touch")
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    check(a.report, a.dev)
