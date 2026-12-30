"""Independent checks on the short-travel policy and motion summaries.

No simulated trajectories, fitted parameters, or optional solvers required.
"""

from __future__ import annotations

import argparse
import itertools
import re
from pathlib import Path

import numpy as np

from benchmarks.io import read
from experiments.clearance import run
from forge.sources import ROOT
from scripts.check_board import indexed, match, require, table

MODES = (
    "ball",
    "plane",
    "none",
    "empirical",
    "shared",
    "mechanics",
    "corrected",
    "local",
    "half",
)
FIXED = ("fixed", "prior", "mix")
ACTIVE = ("protect", "unrestricted", "uniform", "motion", "common", "priced")
RULES = (*FIXED, *ACTIVE, "option")
MAIN = "corrected_protect"
EST = "corrected_bit"
SURFACES = ("none", "plane", "ball", "rail")
WORST = "worst_mm"


def roster(keys, tags=MODES):
    return sorted(t + "_" + s for t in tags for s in keys)


COMPARISONS = {
    "decision": (MAIN, roster(FIXED), WORST),
    "other_bits": (MAIN, [f for f in roster(ACTIVE) if f != MAIN], WORST),
    "ignorance": (MAIN, ["corrected_uniform"], WORST),
    "coin": (MAIN, ["corrected_unrestricted"], WORST),
    "randomize": ("corrected_option", roster(FIXED), WORST),
    "mean": (MAIN, roster(FIXED), "mean_mm"),
    "motion": (EST, roster(["prior"]), "position_mm"),
    "transfer": (EST, [v for v in roster(["bit"]) if v != EST], "position_mm"),
    "fixed_support": (EST, roster(["bit"], SURFACES[:3]), "position_mm"),
}


def coverage(rows, *columns):
    require(
        set(rows) == set(itertools.product(*columns)), "Missing or unexpected cells"
    )


def numeric(r, skip):
    for k, v in r.items():
        if k not in skip:
            require(np.isfinite(float(v)) and float(v) >= -1.0e-9, "Invalid " + k)


def validate(folder, keys):
    p = indexed(table(folder / "decisions.csv"), "case", "group", "rule")
    v = indexed(table(folder / "motion.csv"), "case", "surface", "rule")
    coverage(p, keys, ("known", "rail"), roster(RULES))
    coverage(v, keys, SURFACES, roster(["prior", "bit"]))
    for (k, s, n), r in p.items():
        numeric(r, ("case", "group", "rule"))
        prob = float(r["probe"])
        rate = float(r["contact"])
        require(0 <= prob <= 1 and 0 <= rate <= 1, "Invalid probability")
        match(18 * prob, float(round(18 * prob)))
        if n in roster(FIXED):
            match(prob, 0.0)
        match(float(r["oracle_mm"]), float(p[k, s, MAIN]["oracle_mm"]))
        match(float(r["probe"]), float(p[k, "known", n]["probe"]))
        mean = float(r["mean_mm"])
        match(
            mean,
            float(r["distance_mm"]) + 30 * rate + 0.25 * prob - float(r["oracle_mm"]),
        )
        require(
            mean - 1.0e-9 <= float(r[WORST]) <= float(r["max_mm"]) + 1.0e-9,
            "Bad worst-case average",
        )
    for (k, s, n), r in v.items():
        numeric(r, ("case", "surface", "rule"))
        count = float(r["hits"]) + float(r["miss"])
        match(count, float(v[k, s, EST]["hits"]) + float(v[k, s, EST]["miss"]))
        require(count + float(r["false"]) <= 6 * 159 + 1.0e-8, "Excess events")
        require(
            0 <= float(r["brier"]) <= 1
            and float(r["peak_mm"]) + 1.0e-9
            >= max(float(r["position_mm"]), float(r["late_mm"])),
            "Bad motion metrics",
        )
    quality = indexed(table(folder / "quality.csv"), "phase", "case", "surface")
    reference = {("test", k, s) for k in keys for s in SURFACES}
    history = {("history", f"{j:03d}", s) for j in range(10) for s in SURFACES[:3]}
    require(set(quality) == history | reference, "Incorrect simulation inventory")
    costs = indexed(table(folder / "timing.csv"), "phase", "case", "surface")
    expected = (
        reference
        | history
        | {(stage, "all", "all") for stage in ("prepare", "fit", "score")}
        | {("forecast", k, "all") for k in keys}
    )
    require(set(costs) == expected, "Incomplete timing")
    for r in costs.values():
        numeric(r, ("phase", "case", "surface"))
        require(
            float(r["wall_s"]) > 0
            and float(r["cpu_s"]) >= 0
            and float(r["child_s"]) >= 0,
            "Invalid cost",
        )
    conditions = {}
    for k, r in quality.items():
        numeric(r, ("phase", "case", "surface", "clearance_mm"))
        conditions[k] = (
            float(r["clearance_mm"]) > 0
            and float(r["tracking_mm"]) <= 5.0
            and float(r["accel_m_s2"]) <= 0.01
            and float(r["peak_N"]) <= 5.0
            and float(r["depth_mm"]) <= 1.0
        )
    return p, v, conditions


def game_bounds(folder, keys, decisions):
    """Dual certificate of the true no-signal floor, with one matrix per goal."""
    rows = indexed(table(folder / "oracle.csv"), "case", "goal")
    coverage(rows, keys, [str(i) for i in range(18)])
    for r in rows.values():
        numeric(r, ("case", "goal"))
        risk = np.array(
            [[float(r[f"loss{i}_{j}"]) for j in range(3)] for i in range(6)]
        )
        prior = np.array([float(r[f"prior{j}"]) for j in range(3)])
        mix = np.array([float(r[f"act{i}"]) for i in range(6)])
        require(
            abs(prior.sum() - 1.0) < 1.0e-9
            and abs(mix.sum() - 1.0) < 1.0e-9
            and (risk.min(0) < 1.0e-9).all(),
            "Invalid oracle",
        )
        lo, hi = (risk @ prior).min(), (mix @ risk).max()
        require(abs(lo - hi) < 1.0e-6, "Duality gap")
        match(r["lower_mm"], float(lo))
        match(r["upper_mm"], float(hi))
        match(r["fixed_mm"], float(risk.max(1).min()))
        match(r["with_skip_mm"], float(min(hi, 0.25 + float(r["binary_mm"]))))
    for k in keys:

        def measure(column, case=k):
            return np.mean([float(rows[case, str(i)][column]) for i in range(18)])

        for name in roster(RULES):
            benchmark = (
                measure("lower_mm")
                if name in roster(FIXED)
                else measure("with_skip_mm")
            )
            require(
                float(decisions[k, "known", name][WORST]) + 1.0e-6 >= benchmark,
                "Better than the oracle",
            )


def summary(pair, keys, group, weights):
    p, v, conditions = pair
    scenes = SURFACES[:3] if group == "known" else SURFACES[3:]
    ok = all(
        test
        for (source, _, s), test in conditions.items()
        if source == "history" or s in scenes
    )

    def values(name, column):
        if column in ("mean_mm", WORST):
            return np.array([float(p[k, group, name][column]) for k in keys])
        return np.array(
            [np.mean([float(v[k, h, name][column]) for h in scenes]) for k in keys]
        )

    result = {}
    for label, (name, rivals, field) in COMPARISONS.items():
        y = values(name, field)
        diff = np.stack([values(t, field) - y for t in rivals], axis=1)
        j = int(np.argmin(diff.mean(axis=0)))
        x = values(rivals[j], field)
        gain = float((x - y).mean())
        wins = int(sum(x - y > 1.0e-9))
        interval = None
        selected = {}
        if weights is not None:
            delta = weights @ diff
            best = np.argmin(delta, axis=1)
            interval = np.percentile(
                delta[np.arange(len(best)), best], [2.5, 97.5]
            ).tolist()
            selected = {n: int((best == i).sum()) for i, n in enumerate(rivals)}
        conditions_met = {
            "integrity": ok,
            "interval": interval is not None and interval[0] > 0.0,
            "absolute": gain >= 1.0,
            "relative": gain >= 0.1 * float(x.mean()),
            "wins": wins >= 16,
        }
        if field == "position_mm":
            for f, limit in [("edge_mm", 0.25), ("change_mm", 0.25), ("brier", 0.02)]:
                conditions_met[f] = (
                    float((values(name, f) - values(rivals[j], f)).mean()) <= limit
                )
        result[label] = {
            "rule": name,
            "field": field,
            "reference": rivals[j],
            "rival": float(x.mean()),
            "mean": float(y.mean()),
            "gain": gain,
            "wins": wins,
            "interval": interval,
            "selections": selected,
            "checks": conditions_met,
            "pass": None if weights is None else all(conditions_met.values()),
        }
    return result


def check(folder=ROOT / "results/clearance", dev=False):
    proof = read(folder / "receipt.json")
    require(
        proof["sources"] == run.sources() and proof["development"] is dev,
        "Mismatched source",
    )
    if not dev:
        require(proof["sources"] == read(run.LOCK), "Unregistered method")
    for tag in ("history", "commitments", "responses"):
        require(re.fullmatch("[0-9a-f]{64}", proof[tag]), "Bad " + tag)
    n = 1 if dev else 24
    require(proof["cases"] == n, "Wrong cohort")
    keys = [f"{j:03d}" for j in range(n)]
    data = validate(folder, keys)
    game_bounds(folder, keys, data[0])
    weights = (
        None
        if dev
        else np.random.default_rng(78221).multinomial(n, [1 / n] * n, size=20000) / n
    )
    out = {g: summary(data, keys, g, weights) for g in ("known", "rail")}
    match(read(folder / "gates.json"), out)
    print(
        "Clearance checks",
        n,
        "specimens",
        len(data[0]),
        "policies",
        len(data[1]),
        "forecasts",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "results/clearance")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    check(args.report, args.dev)
