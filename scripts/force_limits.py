"""Post hoc separation of model mismatch and adaptation on bench measurements.

The least-squares oracle receives the full suffix and is ineligible as a
forecast. No parameter fitted with that access is saved.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.tendon.source import RAW, split
from forge.sources import ROOT
from forge.wrench import NOISE, Library, baseline, phase, schedule, system

SCORES = ROOT / "results/tendon"
REPORT = ROOT / "results/exploratory/force-limits.json"
BASES = ("phase", "bank", "choose", "fixed")
CUT = 1000


def radius_deg(u, xy):
    """Distance of the query to the nearest Voronoi face, in angle-pair norm."""
    ref = np.column_stack((u, np.roll(u, -1)))
    match = phase(u, xy)
    separation = np.linalg.norm(ref - ref[match], axis=-1)
    ok = separation > 0.0
    gap = np.sum((ref - xy) ** 2, axis=-1)
    return float(np.min((gap[ok] - gap[match]) / (2 * separation[ok])))


def projection(group, y):
    """Exact best suffix fit of an unrestricted offset and two empirical modes."""
    unladen, loaded = group[:2].mean(0), group[2:].mean(0)
    half = (group[2] - group[3]) * 0.5
    oracle = []
    for i in range(3):
        a = np.column_stack([np.ones(len(y)), loaded[:, i] - unladen[:, i], half[:, i]])
        coef, _, rank, _ = np.linalg.lstsq(a, y[:, i] - loaded[:, i], rcond=None)
        if rank != 3:
            raise ValueError("Degenerate response basis")
        oracle.append(loaded[:, i] + a @ coef)
    return np.column_stack(oracle)


def rms(z):
    return float(1000.0 * np.sqrt(np.sum(z * z, axis=1).mean()))


def widths(g, reg, ix, target):
    x = g[ix].reshape(-1, g.shape[-1])
    h = reg + x.T @ x
    # Each row's maximum change in physical units for a one-unit increase
    # over the minimum of the regularized calibration objective.
    r = target.reshape(-1, g.shape[-1])
    d = (r * np.linalg.solve(h, r.T).T).sum(1)
    return np.sqrt(np.maximum(d, 0.0)).reshape(target.shape[:2])


def analyze(root):
    lib = Library.learn(split("train", root))
    with (SCORES / "trials.csv").open(newline="") as f:
        previous = {
            (r["trial"], r["method"], r["schedule"]): float(r["force_mN"])
            for r in csv.DictReader(f)
        }
    details = []
    phase_gaps = {}
    for grams in (10, 15):
        for j, trial in enumerate(split(str(grams), root)):
            key = f"{grams}g_{j}"
            y, u = trial[:, :6], trial[:, 6]
            out = lib.profiles(u)
            plans = schedule(u[:2], lib, grams)
            phase_gaps[key] = min(radius_deg(ref, u[:2]) for ref in lib.angle)
            for name in BASES:
                all_profiles = out[name]
                group = all_profiles[:, CUT:, :3]
                truth = y[CUT:, :3]
                oracle = projection(group, truth)
                _, design, penalty = system(all_profiles, grams, "joint")
                future = design[CUT:, :3] * NOISE[:3, None]
                for mode in ("uniform", "active", "first", "dense"):
                    ix = plans[mode]
                    v = baseline(all_profiles, grams, ix, y[ix], "joint")[CUT:, :3]
                    main = np.linalg.norm(truth - v, axis=1).mean() * 1000.0
                    np.testing.assert_allclose(
                        main,
                        previous[key, name + "_joint", mode],
                        atol=1.0e-7,
                        rtol=0.0,
                    )
                    floors = rms(truth - oracle)
                    errors = rms(truth - v)
                    excess = rms(v - oracle)
                    np.testing.assert_allclose(
                        errors**2, floors**2 + excess**2, atol=1e-6, rtol=1.0e-10
                    )
                    width = widths(design, penalty, ix, future)
                    details.append(
                        {
                            "trial": key,
                            "base": name,
                            "schedule": mode,
                            "rms_error_mN": errors,
                            "rms_oracle_mN": floors,
                            "rms_excess_mN": excess,
                            "rms_width_mN": rms(width),
                            "outside_components": int(
                                np.count_nonzero(abs(truth - v) > width)
                            ),
                        }
                    )
    return summarize(details, phase_gaps)


def summarize(rows, gaps):
    result = []
    for name in BASES:
        for mode in ("uniform", "active", "first", "dense"):
            values = [r for r in rows if r["base"] == name and r["schedule"] == mode]
            if {r["trial"] for r in values} != set(gaps) or len(values) != 8:
                raise ValueError("Mismatch of case rosters")
            stats = {
                key: float(np.sqrt(np.mean([r[key] ** 2 for r in values])))
                for key in (
                    "rms_error_mN",
                    "rms_oracle_mN",
                    "rms_excess_mN",
                    "rms_width_mN",
                )
            }
            np.testing.assert_allclose(
                stats["rms_error_mN"] ** 2,
                stats["rms_oracle_mN"] ** 2 + stats["rms_excess_mN"] ** 2,
                atol=1e-6,
            )
            result.append(
                {
                    "base": name,
                    "schedule": mode,
                    **stats,
                    "oracle_mse_fraction": (
                        stats["rms_oracle_mN"] / stats["rms_error_mN"]
                    )
                    ** 2,
                    "outside_fraction": sum(r["outside_components"] for r in values)
                    / (4000 * 8 * 3),
                }
            )
    return {
        "exploratory": True,
        "reference": digest(SCORES / "decision.json"),
        "oracle_uses_future_outcomes": True,
        "phase_bound_deg": gaps,
        "pooled": result,
        "trials": rows,
    }


def check():
    given = read(REPORT)
    if len(given["phase_bound_deg"]) != 8 or len(given["trials"]) != 128:
        raise ValueError("Incomplete diagnostic")
    if given != summarize(given["trials"], given["phase_bound_deg"]):
        raise ValueError("Force sensitivity mismatch")
    print("Bench force, 128 diagnostic cases, post hoc")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--source", type=Path, default=RAW)
    opt = p.parse_args()
    if opt.out:
        diagnostic = analyze(opt.source)
        for r in diagnostic["pooled"]:
            print(
                r["base"],
                r["schedule"],
                " ".join(f"{v:.4f}" for v in list(r.values())[2:]),
            )
        print(diagnostic["phase_bound_deg"])
        dump(opt.out, diagnostic)
    else:
        check()
