"""Separate offline camera scheduling test on committed tip forecasts."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from benchmarks.metrics import trigger
from forge.roll import select, station

from .models import ANGLE
from .roster import NAMES

MODES = ("nominal", "guard", "sign", "optimized")
FIRST = 50
TOLERANCE = 3.0


def commit(t, x):
    """Seal both possible future decisions. No access to any readings."""
    if x is None:
        return np.empty(0, dtype=np.uint8)
    i, goal = trigger(t)
    policy = station(t, x, i, goal, start=FIRST, half_angle=ANGLE, error_mm=TOLERANCE)
    payload = json.dumps(policy, allow_nan=False, sort_keys=True).encode()
    return np.frombuffer(payload, dtype=np.uint8)


def decisions(policy, measured):
    """Generate the one bit at sample 49, then apply the committed lookup.

    The two one-bit strategies are separate counterfactual sensor designs.
    Only their respective bits affect their own timing.
    """
    q = policy["query"]
    projection = float(
        1000 * (measured - np.asarray(q["origin"])) @ np.asarray(q["axis"])
    )
    choices = {}
    for mode in MODES:
        spec = policy[mode]
        query = bool(spec is not None and "threshold_mm" in spec)
        bit = projection > spec["threshold_mm"] if query else None
        index = select(policy, mode, bit)
        chosen = spec or policy["guard"]
        choices[mode] = (index, int(query), chosen["bound_mm2"])
    return choices


def costs(base, t, x, raw, y):
    if x is None:
        if raw is not None and len(raw):
            raise ValueError("Unexpected camera policy on failure")
        return [
            {
                **base,
                "method": k,
                "failure": "unavailable",
                "frame": -1,
                "bits": 0,
                "mm": 1000.0,
                "mm2": 1e6,
                "bound_mm2": 0.0,
                "exceeded": 0,
                "precision_mm2": 0.0,
            }
            for k in MODES
        ]
    # Check both responses before using the measurement. Ignore actual
    # observations entirely until the full plan has been reconstructed.
    np.testing.assert_array_equal(raw, commit(t, x))
    plan = json.loads(raw.tobytes())
    i = plan["vertex"]
    all_choices = decisions(plan, y[FIRST - 1, i])
    d = np.linalg.norm(y[FIRST:, i] - plan["goal"], axis=1) * 1000
    oracle = float(d.min())
    result = []
    for k, (frame, bits, bound) in all_choices.items():
        if not FIRST <= frame < len(y):
            raise ValueError("Invalid camera trigger")
        miss = float(d[frame - FIRST])
        excess = max(0.0, miss**2 - oracle**2)
        result.append(
            {
                **base,
                "method": k,
                "failure": "",
                "frame": frame,
                "bits": bits,
                "mm": miss - oracle,
                "mm2": excess,
                "bound_mm2": bound,
                "exceeded": int(excess > bound + 1e-7),
                "precision_mm2": plan["precision_mm2"] if k == "optimized" else 0.0,
            }
        )
    return result


def compare(rows, roster):
    expected = {
        (o, f"{i:03d}", g, m)
        for o in NAMES
        for i, g in enumerate(roster[o]["groups"])
        for m in MODES
    }
    found = Counter((r["object"], r["clip"], r["group"], r["method"]) for r in rows)
    if set(found) != expected or set(found.values()) != {1}:
        raise ValueError("Missing or duplicate planning row")
    fields = ["mm", "mm2", "bits"]
    for r in rows:
        if (
            any(not 0 <= r[k] < float("inf") for k in fields)
            or r["bits"] not in (0, 1)
            or r["exceeded"] not in (0, 1)
            or not 0 <= r["bound_mm2"] < float("inf")
            or not 0 <= r["precision_mm2"] < float("inf")
            or r["exceeded"]
            != int(not r["failure"] and r["mm2"] > r["bound_mm2"] + 1e-7)
            or (r["failure"] and (r["mm"] != 1000.0 or r["mm2"] != 1.0e6))
            or (not r["failure"] and not FIRST <= r["frame"] < 500)
            or (r["method"] in ("guard", "nominal") and r["bits"])
        ):
            raise ValueError("Invalid planning outcome")
    stats = {}
    for m in MODES:
        values = [r for r in rows if r["method"] == m]

        def avg(key, items):
            return float(np.mean([r[key] for r in items]))

        objects = {
            o: {k: avg(k, [r for r in values if r["object"] == o]) for k in fields}
            for o in NAMES
        }
        groups = {
            g: avg("mm", [r for r in values if r["group"] == g])
            for g in sorted({r["group"] for r in values})
        }
        tested = [r for r in values if not r["failure"]]
        stats[m] = {
            "tested": len(tested),
            "mean_bound_over_successes_mm2": avg("bound_mm2", tested)
            if tested
            else None,
            "specimens": objects,
            "groups_mm": groups,
            "mean": {
                k: float(np.mean([v[k] for v in objects.values()])) for k in fields
            },
            "exceeded": sum(r["exceeded"] for r in values),
            "bits": sum(r["bits"] for r in values),
            "precision_mm2": max(r["precision_mm2"] for r in values),
        }
    best = min(MODES[:-1], key=lambda k: (stats[k]["mean"]["mm"], k))
    rival = stats[best]
    opt = stats["optimized"]
    gain = rival["mean"]["mm"] - opt["mean"]["mm"]
    relative = gain / max(1.0e-12, rival["mean"]["mm"])
    criteria = {
        "complete": all(not r["failure"] for r in rows),
        "specimens": all(
            rival["specimens"][o]["mm"] > opt["specimens"][o]["mm"] for o in NAMES
        ),
        "groups": sum(rival["groups_mm"][k] > v for k, v in opt["groups_mm"].items())
        >= 4,
        "gain": gain >= 0.5,
        "relative": relative >= 0.10,
        "squared": opt["mean"]["mm2"] <= rival["mean"]["mm2"],
    }
    return {
        "best": best,
        "gain_mm": gain,
        "relative": relative,
        "criteria": criteria,
        "passed": all(criteria.values()),
        "stats": stats,
    }
