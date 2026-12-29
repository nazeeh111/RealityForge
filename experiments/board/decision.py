"""Registered gates. Recording counts are descriptive, not independent samples."""

from __future__ import annotations

import numpy as np

from . import model

FIXED = ("mean", "median", "mean_fit", "median_fit", "bank")
CAM_LAWS = tuple("cam_" + s for s in model.LAWS)
MAIN = model.PRIMARY
# A single global comparator per question, selected against the candidate
# by held-out mean of the declared metric. Never choose per-clip winners.
QUESTIONS = {
    "correction": (MAIN, model.RIVALS, "mm"),
    "camera": (MAIN, model.BLIND, "mm"),
    "paired_control": (MAIN, ("cam_library_pose", "cam_base"), "mm"),
    "contact": ("cam_varied", CAM_LAWS, "mm"),
    "switching": (
        "cam_switch",
        (*CAM_LAWS, "cam_varied", "cam_latched", *("cam_" + k for k in model.WITHIN)),
        "mm",
    ),
    "corrected_switching": (
        "cam_paired_regime",
        (
            MAIN,
            "cam_paired_menu",
            "cam_paired_latched",
            *("cam_paired_" + k for k in model.LAWS),
        ),
        "mm",
    ),
    "geometry": ("joint", FIXED, "start_mm"),
    "reconstructed_motion": ("joint", FIXED, "mm"),
    "overlap": ("joint", ("independent",), "start_mm"),
    "inspection": ("selected", ("fixed", "average"), "visible_mm"),
    "inspection_motion": ("selected", ("fixed", "average"), "mm"),
    "tracking": (MAIN, model.RIVALS, "miss"),
    "nearest_pair": (MAIN, model.RIVALS, "pair_regret_mm"),
}


def sets(keys):
    return {
        "all": keys,
        "later": [k for k in keys if k[:8] != "20261021"],
        **{
            d: [k for k in keys if k.startswith(d)]
            for d in sorted({k[:8] for k in keys})
        },
    }


def vector(rows, name, metric, group):
    return np.array([float(rows[k][name][metric]) for k in group])


def decide(rows, dev=False, questions=QUESTIONS):
    cohort = sets(sorted(rows))
    keys = cohort["all"]
    dates = list(cohort)[2:]
    if not dev and [len(z) for z in cohort.values()] != [25, 9, 16, 3, 6]:
        raise ValueError("Incomplete evaluation cohort")
    out = {}
    for title, (name, rivals, metric) in questions.items():

        def mean(n, m=metric, group=keys):
            return float(vector(rows, n, m, group).mean())

        best = min(rivals, key=lambda n: (mean(n), n))
        a = mean(name)
        b = mean(best)
        gain = vector(rows, best, metric, keys) - vector(rows, name, metric, keys)
        wins = int((gain > 0.0).sum())
        savings = {
            g: mean(best, metric, k) - mean(name, metric, k)
            for g, k in cohort.items()
            if k
        }
        days = sum(savings[k] > 0.0 for k in dates)
        delta = mean(name, "delta_mm") - mean(best, "delta_mm")
        edges = mean(name, "edge_mm") - mean(best, "edge_mm")
        valid_field = (
            "start_failed" if metric in ("start_mm", "visible_mm") else "failed"
        )
        fails = int(vector(rows, name, valid_field, keys).sum())
        min_gap = {"miss": 0.05, "unread_mm": 0.5}.get(metric, 1.0)
        conditions = {
            "absolute": b - a >= min_gap,
            "relative": b > 0.0 and b - a >= 0.1 * b,
            "wins": wins >= 16,
            "dates": days >= 2,
            "later": savings.get("later", 0.0) > 0.0,
            "finite": fails == 0,
        }
        if metric == "unread_mm":
            delta = mean(name, "unread_change_mm") - mean(best, "unread_change_mm")
        if metric in ("mm", "unread_mm"):
            conditions.update({"response": delta <= 0.25, "edges": edges <= 0.5})
        out[title] = {
            "candidate": name,
            "rival": best,
            "count": len(rivals),
            "metric": metric,
            "candidate_mean": a,
            "rival_mean": b,
            "saving": b - a,
            "fraction": (b - a) / b if b else None,
            "median_saving": float(np.median(gain)),
            "range": [float(gain.min()), float(gain.max())],
            "by_group": savings,
            "wins": wins,
            "date_wins": days,
            "failures": fails,
            "response_penalty_mm": delta,
            "edge_penalty_mm": edges,
            "checks": conditions,
            "pass": all(conditions.values()) if not dev else None,
        }
    return out


def initialization(rows, dev=False):
    """Paired practical margins, not population noninferiority testing."""
    groups = sets(sorted(rows))

    def difference(metric, group="all"):
        return vector(rows, "joint", metric, groups[group]) - vector(
            rows, MAIN, metric, groups[group]
        )

    diff = difference("mm")
    dates = {d: float(difference("mm", d).mean()) for d in groups if groups[d]}
    tracked = float(vector(rows, MAIN, "mm", groups["all"]).mean())
    checks = {
        "mean": float(diff.mean()) <= 1.0,
        "relative": float(diff.mean()) <= 0.15 * tracked,
        "tail": float(np.quantile(diff, 0.9)) <= 3.0,
        "every_date": all(v <= 2.0 for v in dates.values()),
        "one_second": float(difference("delta_mm").mean()) <= 0.25,
        "edges": float(difference("edge_mm").mean()) <= 0.5,
        "retained": all(
            not rows[k][m]["failed"] for k in rows for m in ("joint", MAIN)
        ),
    }
    return {
        "reference": MAIN,
        "reconstruction": "joint",
        "cost_mm": float(diff.mean()),
        "reference_mm": tracked,
        "reconstruction_mm": float((tracked + diff).mean()),
        "p90_cost_mm": float(np.quantile(diff, 0.9)),
        "worst_cost_mm": float(diff.max()),
        "by_group_mm": dates,
        "checks": checks,
        "pass": all(checks.values()) if not dev else None,
    }
