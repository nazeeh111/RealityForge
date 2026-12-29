"""Frozen comparison and decision rules for repeated-command force prediction."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from forge.sources import ROOT
from forge.wrench import ADAPT, PROFILES, Adapter

HERE = Path(__file__).resolve().parent
LOCK = HERE / "lock.json"
LENGTH = 5000
CUTOFF = 1000
MASSES = (10, 15)
KEYS = {f"{m}g_{j}": m for m in MASSES for j in range(4)}
BUDGETS = ("start", "uniform", "first", "random", "grid", "active", "dense")
VIEW = (*BUDGETS, "start_tail")
PAIRS = tuple(
    (base, kind)
    for base in PROFILES
    for kind in ADAPT
    if base == "phase" or kind in ("joint", "pooled")
)
METHODS = ("hold", "phase_blind", *(f"{b}_{a}" for b, a in PAIRS))
PRIMARY = "phase_joint"
FIELDS = (
    "force_mN",
    "moment_mNm",
    "change_mN",
    "change_mNm",
    "last_mN",
    "p95_mN",
    "peak_mN",
    "peak_regret_mN",
)
PENALTY = 100000.0


def frozen():
    paths = [
        *HERE.glob("*.py"),
        ROOT / "forge/wrench.py",
        ROOT / "docs/tendon-split.md",
        ROOT / "docs/tendon.md",
        ROOT / "benchmarks/io.py",
        ROOT / "forge/sources.py",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def verify():
    if frozen() != read(LOCK):
        raise ValueError("Method or protocol changed")
    return digest(LOCK)


def blockhash(y):
    return hashlib.sha256(np.ascontiguousarray(y, dtype="<f8").tobytes()).hexdigest()


def forecast(profiles, grams, indices, readings):
    """No test observations outside the current arm's permitted measurements."""
    n = profiles["phase"].shape[1]
    if (
        set(profiles) != set(PROFILES)
        or readings.shape != (len(indices), 6)
        or indices.dtype.kind not in ("u", "i")
        or indices.ndim != 1
        or len(indices) < 2
        or indices[0] != 0
        or indices[1] != 1
        or indices[-1] >= min(n, CUTOFF)
        or np.any(indices[1:] <= indices[:-1])
        or not np.isfinite(readings).all()
    ):
        raise ValueError("Invalid calibration packet")
    out = {"hold": np.broadcast_to(readings[-1], (n, 6))}
    phase = profiles["phase"]
    out["phase_blind"] = Adapter.learn(
        phase[:, indices], 5.0, readings, "joint"
    ).predict(phase)
    for base, kind in PAIRS:
        group = profiles[base]
        fit = Adapter.learn(group[:, indices], grams, readings, kind)
        out[base + "_" + kind] = fit.predict(group)
    return out


def metric(y, hat):
    """Mean vector distances, plus one clocked decision on resultant force."""
    if (
        y.shape != hat.shape
        or y.ndim != 2
        or y.shape[1] != 6
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected a complete six-channel suffix")
    if not np.isfinite(hat).all() or abs(hat).max() > 100:
        return {**dict.fromkeys(FIELDS, PENALTY), "failed": 1}
    delta = (hat - y) * 1000.0
    force = np.linalg.norm(delta[:, :3], axis=1)
    dif = delta[10:] - delta[:-10]

    def magnitude(v):
        return np.convolve(
            np.linalg.norm(v[:, :3], axis=1) * 1000, np.ones(5) / 5, mode="valid"
        )

    truth = magnitude(y)
    guessed = magnitude(hat)
    return {
        "force_mN": float(force.mean()),
        "moment_mNm": float(np.linalg.norm(delta[:, 3:], axis=1).mean()),
        "change_mN": float(np.linalg.norm(dif[:, :3], axis=1).mean()),
        "change_mNm": float(np.linalg.norm(dif[:, 3:], axis=1).mean()),
        "last_mN": float(force[-500:].mean()),
        "p95_mN": float(np.quantile(force, 0.95)),
        "peak_mN": float(abs(guessed.max() - truth.max())),
        "peak_regret_mN": float(truth.max() - truth[np.argmax(guessed)]),
        "failed": 0,
    }


def questions():
    return {
        "profile": (
            ("uniform", PRIMARY),
            [("uniform", m) for m in METHODS if m != PRIMARY],
        ),
        "selection": (
            ("uniform", "choose_joint"),
            [
                ("uniform", b + "_joint")
                for b in PROFILES
                if b not in ("phase", "choose")
            ],
        ),
        "timing": (
            ("active", PRIMARY),
            [(p, PRIMARY) for p in ("uniform", "random", "first", "grid")],
        ),
    }


def summarize(rows, *, no_copy_warning=True):
    grid = {(r["trial"], r["schedule"], r["method"]): r for r in rows}
    expected = {(k, b, m) for k in KEYS for b in VIEW for m in METHODS}
    if len(grid) != len(rows) or set(grid) != expected:
        raise ValueError("Missing, duplicated or unexpected scores")
    failures = sum(int(r["failed"]) for r in rows if r["schedule"] != "start_tail")

    def contrast(label, field, include=None):
        return np.array(
            [grid[k, *label][field] for k in KEYS if include is None or k in include]
        )

    def mean(pair, ids=None):
        return float(contrast(pair, FIELDS[0], ids).mean())

    def best(pairs, ids=None):
        return min(pairs, key=lambda p: (mean(p, ids), p))

    out = {}
    for name, (candidate, rivals) in questions().items():
        ref = best(rivals)
        gaps = {f: contrast(ref, f) - contrast(candidate, f) for f in FIELDS}
        by_load = {
            str(m): float(
                np.mean(
                    [
                        g
                        for g, load in zip(gaps[FIELDS[0]], KEYS.values(), strict=True)
                        if load == m
                    ]
                )
            )
            for m in MASSES
        }
        loo = []
        for trial in KEYS:
            indices = set(KEYS) - {trial}
            loo.append(mean(best(rivals, indices), indices) - mean(candidate, indices))
        gains = {k: float(v.mean()) for k, v in gaps.items()}
        wins = int(np.count_nonzero(gaps[FIELDS[0]] > 0))
        tests = {
            "gain": gains["force_mN"] >= 5.0,
            "fraction": gains["force_mN"] >= 0.1 * mean(ref),
            "wins": wins >= 6,
            "both_loads": min(by_load.values()) > 0.0,
            "moment": gains["moment_mNm"] >= -0.1,
            "transients": gains["change_mN"] >= -2.0,
            "complete": failures == 0,
            "copies": no_copy_warning,
        }
        out[name] = {
            "candidate": list(candidate),
            "reference": list(ref),
            "reference_mN": mean(ref),
            "candidate_mN": mean(candidate),
            "gain": gains,
            "wins": wins,
            "by_load_mN": by_load,
            "paired_mN": dict(zip(KEYS, gaps[FIELDS[0]].tolist(), strict=True)),
            "omit_one_trial_mN": loo,
            "criteria": tests,
            "passed": all(tests.values()),
        }
    averages = []
    for label, keys in (
        ("all", list(KEYS)),
        *((f"{m}g", [k for k, load in KEYS.items() if load == m]) for m in MASSES),
    ):
        for b in VIEW:
            for model in METHODS:
                averages.append(
                    {
                        "group": label,
                        "schedule": b,
                        "method": model,
                        **{
                            f: float(contrast((b, model), f, keys).mean())
                            for f in FIELDS
                        },
                    }
                )
    return {
        "scores": len(rows),
        "predictions": len(KEYS) * len(BUDGETS) * len(METHODS),
        "failed": failures,
        "trials": len(KEYS),
        "specimens": 1,
        "decisions": out,
    }, averages
