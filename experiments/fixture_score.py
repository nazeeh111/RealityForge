"""Score a complete cross-engine experiment after all policies are sealed."""

from __future__ import annotations

import csv

import numpy as np

from benchmarks.io import digest, dump, read
from benchmarks.metrics import score
from forge.support import FAMILIES

from .fixture_data import PROGRAMS, SUPPORTS
from .fixture_decision import TASKS, score_plans
from .fixture_run import TRAIN, check_receipt, masked

FIXED = ("none", "plane", "ball", "both")
METHODS = tuple(f + s for f in FAMILIES for s in ("", "_mean", "_hybrid")) + (
    "delay",
    "rigid",
)
METRICS = (
    "mm",
    "edge_mm",
    "length_mm",
    "response_mm",
    "boundary_deg",
    "trigger_mm",
    "late_mm",
)
PLANS = (
    "none",
    "nominal",
    "robust",
    "random",
    "spread",
    "full",
    "oracle_mm",
    "guarded",
    "abstain",
)


def write(path, rows):
    with path.open("w", newline="") as stream:
        out = csv.DictWriter(
            stream, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        out.writeheader()
        out.writerows(rows)


def confusion(pred, force):
    if (
        pred.shape != force.shape
        or force.ndim != 1
        or len(force) < 3
        or pred.dtype != np.bool_
        or not np.isfinite(force).all()
        or np.min(force) < 0
    ):
        raise ValueError("Missing or invalid contact information")
    actual = force[2:] > 0.005
    guess = pred[2:]
    a = np.flatnonzero(actual)
    b = np.flatnonzero(guess)
    result = {
        "tp": int((guess & actual).sum()),
        "fp": int((guess & ~actual).sum()),
        "fn": int((actual & ~guess).sum()),
        "tn": int((~actual & ~guess).sum()),
    }
    if len(a) and len(b):
        result["onset_ms"] = int(abs(a[0] - b[0]) * 10)
    return result


def aggregate(rows, fields):
    if not rows:
        raise ValueError("No eligible results")
    return {k: float(np.mean([r[k] for r in rows])) for k in fields}


def combine(rows):
    result = aggregate(rows, METRICS)
    if "tp" in rows[0]:
        counts = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
        tp, fp, fn = [counts[k] for k in ("tp", "fp", "fn")]
        result.update(counts)
        if 2 * tp + fp + fn:
            result["f1"] = float(2 * tp / (2 * tp + fp + fn))
        onset = [r["onset_ms"] for r in rows if "onset_ms" in r]
        result["onsets"] = len(onset)
        if onset:
            result["onset_ms"] = float(np.mean(onset))
    return result


def analyze(rows, plans, n):
    expected = {
        (i, s, a[0], m)
        for i in range(n)
        for s in SUPPORTS
        for a in PROGRAMS[TRAIN:]
        for m in METHODS
    }
    actual = {(r["specimen"], r["surface"], r["action"], r["method"]) for r in rows}
    if (
        actual != expected
        or len(rows) != len(expected)
        or not all(np.isfinite(r["mm"]) for r in rows)
    ):
        raise ValueError("Incomplete simulation scores")
    need = {(i, s, *task) for i in range(n) for s in SUPPORTS for task in TASKS}
    available = {
        (p["specimen"], p["surface"], p["marker"], p["dy_mm"], p["z_mm"]) for p in plans
    }
    if available != need or len(need) != len(plans):
        raise ValueError("Incomplete decisions")
    if not all(np.isfinite(r[k]) for r in rows for k in METRICS) or not all(
        np.isfinite(p[k]) for p in plans for k in PLANS
    ):
        raise ValueError("Nonfinite prediction or decision score")
    grouped = {}
    policy = {}
    eligible = [r for r in rows if r["surface"] != "rail"]
    for support in ("known", *SUPPORTS):

        def ok(r, support=support):
            return (
                r["surface"] != "rail"
                if support == "known"
                else r["surface"] == support
            )

        grouped[support] = {
            m: combine([r for r in rows if ok(r) and r["method"] == m]) for m in METHODS
        }
        policy[support] = aggregate([r for r in plans if ok(r)], PLANS)
    table = grouped["known"]
    matrix = np.asarray(
        [
            [
                np.mean(
                    [
                        r["mm"]
                        for r in eligible
                        if r["method"] == m and r["specimen"] == i
                    ]
                )
                for m in ("switch", *FIXED)
            ]
            for i in range(n)
        ]
    )
    best = min(FIXED, key=lambda m: table[m]["mm"])
    raw = matrix[:, 1 + FIXED.index(best)] - matrix[:, 0]
    ix = np.random.default_rng(409978).integers(0, n, (10000, n))
    means = matrix[ix].mean(1)
    delta = means[:, 1:].min(axis=1) - means[:, 0]
    ci = np.quantile(delta, [0.025, 0.975]).tolist()
    gain = float(raw.mean())
    improvement = gain / table[best]["mm"]
    f1_gap = table["switch"].get("f1", 0) - table[best].get("f1", 0)
    wins = int((raw > 0).sum())
    passed = bool(
        gain >= 3
        and improvement >= 0.15
        and f1_gap >= -0.05
        and wins >= 9
        and ci[0] > 0
    )
    return {
        "simulation_only": True,
        "known_surface_comparison": {
            "competitor": best,
            "gain_mm": gain,
            "gain_fraction": improvement,
            "f1_gap": f1_gap,
            "wins": wins,
            "interval": ci,
            "passed": passed,
            "individual_gains_mm": raw.tolist(),
        },
        "motion": grouped,
        "planning": policy,
        "model_prior_only": aggregate(
            [p for p in plans if p["surface"] == "none"],
            (
                "prior_forecast_mm",
                "prior_worst_bias_mm",
                "prior_lower_bound_mm",
                "abstain",
            ),
        ),
    }


def score_all(root, n, lock, report):
    seal = read(root / "sealed.json")
    if seal["lock"] != lock or len(seal["files"]) != n:
        raise ValueError("Incorrect seal")
    receipts = []
    rows = []
    plans = []
    fit = []
    for i in range(n):
        key = f"{i:03d}"
        src = root / "input" / key
        dest = root / "forecast" / key
        if digest(dest / "receipt.json") != seal["files"][i]:
            raise ValueError("Modified receipt")
        receipts.append(check_receipt(src, dest, lock))
    for i, receipt in enumerate(receipts):
        key = f"{i:03d}"
        src = root / "input" / key
        dest = root / "forecast" / key
        ts = masked(src)
        commitments = read(dest / "policies.json")
        identity = read(root / "oracle" / key / "pairing.json")
        if set(identity) != set(SUPPORTS) or len(identity) != len(SUPPORTS):
            raise ValueError("Wrong pairing")
        for j, support in enumerate(identity):
            label = f"scene{j}"
            where = root / "oracle" / key / support
            meta = read(where / "index.json")
            if (
                meta["sim"] != digest(where / "result.npz")
                or meta["support"] != support
                or meta["lock"] != lock
            ):
                raise ValueError("Altered ground truth")
            if not meta["max_tip_mm"] < 5.0:
                raise ValueError("Control tracking error exceeds 5 mm")
            with (
                np.load(where / "result.npz", allow_pickle=False) as data,
                np.load(src / (label + ".npz"), allow_pickle=False) as seen,
                np.load(dest / (label + ".npz"), allow_pickle=False) as out,
            ):
                y = data["xyz"]
                force = data["force"]
                if (
                    force.shape != (len(PROGRAMS), len(ts[0].driver))
                    or y.shape != (len(PROGRAMS), len(ts[0].driver), 13, 3)
                    or not all(
                        np.isfinite(data[k]).all()
                        for k in ("force", "xyz", "alignment")
                    )
                ):
                    raise ValueError("Invalid instrument recording")
                if abs(meta["max_tip_mm"] - 1000 * np.max(data["alignment"])) > 1.0e-7:
                    raise ValueError("Endpoint summary differs from measurements")
                np.testing.assert_array_equal(y[:TRAIN], seen["y"])
                case = {"specimen": i, "surface": support}
                for row in score_plans(commitments, ts[0], y, out["switch_mean"]):
                    plans.append({**case, **row})
                for family, info in receipt["fits"][label].items():
                    fit.append(
                        {
                            **case,
                            "family": family,
                            "selected": info["winner"]["surface"],
                            "fit_mm": info["fit_mm"],
                            "max_tip_mm": meta["max_tip_mm"],
                            "generator_wall_s": meta["cost"]["generator"]["wall_s"],
                            "generator_cpu_s": meta["cost"]["generator"]["engine_cpu_s"]
                            + meta["cost"]["generator"]["cpu_s"],
                        }
                    )
                for m in METHODS:
                    pred = out[m]
                    if len(pred) != len(ts) - TRAIN:
                        raise ValueError("Incomplete prediction sequence")
                    flags = out[m + "_contact"] if m in FAMILIES else None
                    for k, t in enumerate(ts[TRAIN:]):
                        q = pred[k]
                        idx = TRAIN + k
                        np.testing.assert_allclose(q[:2], t.start, rtol=0, atol=1.0e-9)
                        np.testing.assert_allclose(
                            q[:, t.fixed], t.driver[:, t.fixed, 1:], rtol=0, atol=1.0e-9
                        )
                        s = score(t, q, y[idx])
                        row = {
                            **case,
                            "action": PROGRAMS[idx][0],
                            "method": m,
                            **{v: s[v] for v in METRICS},
                        }
                        if flags is not None:
                            row.update(confusion(flags[k], force[idx]))
                        rows.append(row)
    result = analyze(rows, plans, n)
    result["max_equivalent_difference_m"] = max(q["parked_gap_m"] for q in receipts)
    result["control_error_mm"] = max(r["max_tip_mm"] for r in fit)
    result["recoveries"] = {
        s: sum(
            r["selected"] == s
            for r in fit
            if r["family"] == "switch" and r["surface"] == s
        )
        for s in SUPPORTS
    }
    report.mkdir(parents=True, exist_ok=True)
    dump(report / "summary.json", result)
    dump(report / "receipts.json", receipts)
    write(report / "trials.csv", rows)
    write(report / "decisions.csv", plans)
    write(report / "support.csv", fit)
    print(result["known_surface_comparison"])
    print("maximum difference vs parked", result["max_equivalent_difference_m"])
    for g in ("known", "rail"):
        print(g, {k: round(v["mm"], 2) for k, v in result["motion"][g].items()})
        print("plans", result["planning"][g])
