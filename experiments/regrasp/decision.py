"""Prespecified comparisons. The two specimens are the unit of averaging."""

from collections import Counter

import numpy as np

from . import models
from .roster import NAMES

DISTANCES = (
    "down_mm",
    "mm",
    "tips_mm",
    "tail_mm",
    "down_response_mm",
    "response_mm",
    "down_edge_mm",
    "edge_mm",
    "length_mm",
    "boundary_deg",
    "early_mm",
    "late_mm",
    "worst_mm",
    "max_stretch",
    "trigger_mm",
    "online_mm",
    "imputation_mm",
    "hidden_mm",
)
PENALTY = 1000.0


def evaluate(rows, roster):
    methods = models.methods()
    expected = {
        (o, f"{i:03d}", code, (group))
        for o in NAMES
        for i, group in enumerate(roster[o]["groups"])
        for code in methods
    }
    counts = Counter((r["object"], r["clip"], r["method"], r["group"]) for r in rows)
    if (
        set(counts) != expected
        or set(counts.values()) != {1}
        or len(methods) != len(set(methods))
    ):
        raise ValueError("Expected exactly one score per motion and method")
    buckets = {}
    for r in rows:
        for key in DISTANCES:
            if not 0 <= r[key] < float("inf") or (r["failure"] and r[key] != PENALTY):
                raise ValueError("Incomplete scores or missing failure cost")
        buckets.setdefault((r["object"], r["method"], r["group"]), []).append(r)
    groups = {name: sorted(set(roster[name]["groups"])) for name in NAMES}
    labels = [(o, g) for o in NAMES for g in groups[o]]
    means = []

    def record(o, m, g, values):
        means.append(
            {
                "object": o,
                "method": m,
                "group": g,
                "count": len(values),
                "failures": sum(bool(r["failure"]) for r in values),
                **{k: float(np.mean([r[k] for r in values])) for k in DISTANCES},
            }
        )

    for m in methods:
        for name in NAMES:
            by = []
            for g in groups[name]:
                values = buckets[name, m, g]
                record(name, m, g, values)
                by.extend(values)
            record(name, m, "all", by)
        pair = [
            r
            for r in means
            if r["group"] == "all" and r["object"] in NAMES and r["method"] == m
        ]
        means.append(
            {
                "object": "balanced",
                "method": m,
                "group": "all",
                "count": sum(r["count"] for r in pair),
                "failures": sum(r["failures"] for r in pair),
                **{k: float(np.mean([r[k] for r in pair])) for k in DISTANCES},
            }
        )
    table = {(r["object"], r["method"], r["group"]): r for r in means}

    def compare(
        candidate, rivals, key="down_mm", absolute=3.0, relative=0.15, motion=True
    ):
        def get(code, metric=key, obj="balanced", group="all"):
            return table[obj, code, group][metric]

        best = min(rivals, key=lambda m: (get(m), m))
        gain = get(best) - get(candidate)
        denominator = max(1.0e-12, get(best))
        per_object = {o: get(best, key, o) - get(candidate, key, o) for o in NAMES}
        oracle = {
            o: min(get(m, key, o) for m in rivals) - get(candidate, key, o)
            for o in NAMES
        }
        gaps = {g: get(best, key, o, g) - get(candidate, key, o, g) for o, g in labels}
        leave = {}
        for out, hold in labels:
            if len(groups[out]) == 1:
                continue

            def drop(m, out=out, hold=hold):
                q = table[out, m, "all"]
                g = table[out, m, hold]
                remaining = (q[key] * q["count"] - g[key] * g["count"]) / (
                    q["count"] - g["count"]
                )
                return (
                    remaining + sum(get(m, key, n) for n in NAMES if n != out)
                ) / len(NAMES)

            leave[hold] = min(drop(m) for m in rivals) - drop(candidate)
        deltas = {k: get(candidate, k) - get(best, k) for k in DISTANCES}
        criteria = {
            "absolute": gain >= absolute,
            "relative": gain / denominator >= relative,
            "specimens": min(per_object.values()) > 0,
            "groups": sum(v > 0 for v in gaps.values()) >= 4,
            "complete": all(get(m, "failures") == 0 for m in (candidate, *rivals)),
        }
        if motion:
            criteria.update(
                motion=deltas["down_response_mm"] <= 0.25,
                edges=deltas["down_edge_mm"] <= 0.50,
            )
        return {
            "candidate": candidate,
            "compared_with": list(rivals),
            "best": best,
            "metric": key,
            "rival": get(best),
            "estimate": get(candidate),
            "gain_mm": gain,
            "relative": gain / denominator,
            "by_specimen_mm": per_object,
            "hindsight_specimen_mm": oracle,
            "by_group_mm": gaps,
            "leave_one_group_out_mm": leave,
            "change": deltas,
            "criteria": criteria,
            "passed": all(criteria.values()),
        }

    broad = models.conventional()
    references = [m for group in models.REFERENCES for m in models.candidates(group)]
    return means, {
        "transfer": compare(models.PRIMARY, broad),
        "reference": compare(models.PRIMARY, references),
        "nonlinearity": compare(
            models.PRIMARY, ["jacobian", "quadratic"], absolute=1.0, relative=0.10
        ),
        "side_chain": compare(models.PRIMARY, models.TRANSFERS, "tips_mm", 2.0, 0.10),
        "paired": compare(
            "paired", models.MASKED[:3], "imputation_mm", 2.0, 0.10, False
        ),
        "projection": compare(
            "axis_selected", models.SCALAR[:3], "imputation_mm", 1.0, 0.10, False
        ),
        "learned_residual": compare(
            "residual_projected", [models.PRIMARY], absolute=1.0, relative=0.10
        ),
    }
