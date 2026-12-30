"""Score expected action regret and complete motion after freezing every branch."""

from __future__ import annotations

import csv

import numpy as np

from benchmarks.io import digest, dump, read

from ..fixture_data import SUPPORTS
from ..fixture_decision import COORDS, TASKS
from . import method, run

PRIMARY = "corrected_task"
MOTION = "corrected_bit"
NO_ACTION = tuple(k + "_none" for k in method.MODES)
OTHER_ACTION = tuple(
    k + "_" + p
    for k in method.MODES
    for p in ("motion", "blind", "task")
    if k + "_" + p != PRIMARY
)
OTHER_MOTION = tuple(k + "_bit" for k in method.MODES if k != "corrected")


def positive(x, query):
    j = query["site"]
    if type(j) is not int or not 0 <= j < len(COORDS) or not np.isfinite(query["cut"]):
        raise ValueError("Unrecognized threshold")
    return float(np.clip(0.5 + (x[j] - query["cut"]) / (2 * method.BAND), 0.0, 1.0))


def value(true, p, rule):
    if rule["site"] == -1:
        if rule["no"] != rule["yes"]:
            raise ValueError("A constant policy must use one action")
        prob = 0.0
    else:
        prob = positive(p, rule)
    a, b = rule["no"], rule["yes"]
    if not all(type(z) is int and 0 <= z < 6 for z in (a, b)):
        raise ValueError("Unknown option")
    if a == b:
        return true[a]
    return (1 - prob) * true[a] + prob * true[b]


def motion(pred, contact, x, event):
    """One row per reset action. Truth supplies positions and peak forces."""
    err = (pred[:, 2:, method.FREE] - x[:, 2:, method.FREE]) * 1000
    link = np.diff(pred[:, 2:, 1:], axis=2)
    target = np.diff(x[:, 2:, 1:], axis=2)

    def length(a):
        return np.linalg.norm(a, axis=-1)

    dist = length(err)
    q = contact[:, 2:]
    flag = q >= 0.5
    y = event[:, 2:]
    return {
        "mm": dist.mean((1, 2)),
        "late_mm": dist[:, -40:].mean((1, 2)),
        "peak_mm": dist.max((1, 2)),
        "change_mm": length(err[:, 10:] - err[:, :-10]).mean((1, 2)),
        "edge_mm": length(1000 * (link - target)).mean((1, 2)),
        "length_mm": (1000 * abs(length(link) - length(target))).mean((1, 2)),
        "brier": np.square(q - y).mean(1),
        "hits": (flag & y).sum(1),
        "false": (flag & ~y).sum(1),
        "miss": (~flag & y).sum(1),
        "events": y.sum(1),
    }


def policy_rows(k, h, name, pred, x, force):
    doc, pos, contact = pred
    event = force > 0.005
    actual = method.Menu(x[None], event[None])
    answer = method.readings(actual.position)[:, 0]
    truth = method.losses(actual)[:, :, 0]
    # Independent checks use explicit terminal sample slices and scalar
    # coordinates. No oracle outcome is used to select a policy.
    for j, (a, t, i, d) in enumerate(COORDS):
        if abs(answer[j] - 1000 * (x[a, t, i, d] - x[a, 1, i, d])) > 1e-9:
            raise ValueError("Different measurement channel")
    if len(doc["plans"]) != len(TASKS) * len(method.FEE):
        raise ValueError("Missing target")
    plan = []
    for i, item in enumerate(doc["plans"]):
        marker, y, z = TASKS[i % len(TASKS)]
        fee = method.FEE[i // len(TASKS)]
        goal = x[0, 1, marker].copy() * 1000
        goal[1] += y
        goal[2] = z
        gap = np.linalg.norm(1000 * x[3:, -20:, marker] - goal, axis=-1).mean(1)
        penalty = event[3:, -20:].mean(1) * fee
        np.testing.assert_allclose(truth[i], gap + penalty, atol=1e-9, rtol=0)
        for p in method.POLICIES:
            rule = item[p]
            expected = value(truth[i], answer, rule)
            plan.append(
                {
                    "case": k,
                    "surface": h,
                    "task": i % len(TASKS),
                    "fee": int(fee),
                    "rule": name + "_" + p,
                    "regret_mm": float(expected - truth[i].min()),
                    "oracle_mm": float(truth[i].min()),
                    "target_mm": float(value(gap, answer, rule)),
                    "contact_fraction": float(
                        value(event[3:, -20:].mean(1), answer, rule)
                    ),
                    "forecast_mm": rule["estimated"],
                    "changes": float(rule["no"] != rule["yes"]),
                    "positive": positive(answer, rule) if p != "none" else 0.0,
                    "expected_positive": rule.get("yes_mass", 0.0),
                }
            )
    prob = positive(answer, doc["probe"])
    raw, no, yes = [
        motion(y, z, x[3:], event[3:]) for y, z in zip(pos, contact, strict=True)
    ]
    records = []
    for label, metrics in (
        ("none", raw),
        ("bit", {key: (1 - prob) * v + prob * yes[key] for key, v in no.items()}),
    ):
        for i in range(6):
            records.append(
                {
                    "case": k,
                    "surface": h,
                    "rule": name + "_" + label,
                    "option": i,
                    **{tag: float(v[i]) for tag, v in metrics.items()},
                }
            )
    return plan, records


def verify_outputs(root, base, dev):
    keys = run.verify(root, base, dev)
    doc = read(root / "complete.json")
    proof = digest(root / "issued.json")
    if doc["issued"] != proof or sorted(doc["responses"]) != sorted(
        k + "/" + h for k in keys for h in SUPPORTS
    ):
        raise ValueError("Incomplete simulation")
    for k in keys:
        for h in SUPPORTS:
            home = root / "reference" / k / h
            path = home / "receipt.json"
            r = read(path)
            if (
                r["case"] != k
                or r["support"] != h
                or r["proof"] != proof
                or digest(path) != doc["responses"][k + "/" + h]
                or digest(home / "motion.npz") != r["motion"]
            ):
                raise ValueError("Different simulated outcome")
    return keys


def summarize(rows):
    totals = {}
    for item in rows:
        group = (item["case"], item["surface"], item["rule"], item.get("fee", -1))
        totals.setdefault(group, []).append(item)
    out = []
    for (k, h, label, fee), items in sorted(totals.items()):
        fields = set(items[0]) - {"case", "surface", "rule", "fee", "option", "task"}
        out.append(
            {
                "case": k,
                "surface": h,
                "rule": label,
                "fee": fee,
                **{q: float(np.mean([r[q] for r in items])) for q in sorted(fields)},
            }
        )
    return out


def comparison(rows, keys, rule, competitors, metric, fee, supports, dev, alignment):
    ref = {(x["case"], x["surface"], x["rule"]): x for x in rows if x["fee"] == fee}

    def field(name, label):
        return np.array(
            [np.mean([ref[k, h, name][label] for h in supports]) for k in keys]
        )

    y = field(rule, metric)
    names = sorted(competitors)
    diffs = np.stack([field(n, metric) - y for n in names])
    j = int(np.argmin(diffs.mean(1)))
    rival = names[j]
    spread = diffs[j]
    mu = float(spread.mean())
    avg = float(y.mean())
    lower = upper = None
    chosen = {}
    if not dev:
        rng = np.random.default_rng(44711)
        R = rng.multinomial(len(keys), np.full(len(keys), 1.0 / len(keys)), size=20000)
        gains = R @ diffs.T / len(keys)
        lower, upper = np.quantile(gains.min(1), [0.025, 0.975]).tolist()
        freq = np.bincount(gains.argmin(1), minlength=len(names))
        chosen = {n: int(c) for n, c in zip(names, freq, strict=True)}
    checks = {
        "absolute": mu >= 1.0,
        "relative": mu >= 0.10 * (mu + avg),
        "wins": int((spread > 1e-9).sum()) >= 16,
        "tracking": alignment[0] <= 5,
        **({"root": alignment[1] <= 0.01} if alignment[1] is not None else {}),
        "interval": lower is not None and lower > 0,
    }
    if metric == "mm":
        for label, margin in (("edge_mm", 0.25), ("change_mm", 0.25), ("brier", 0.02)):
            checks[label] = bool(
                (field(rule, label) - field(rival, label)).mean() <= margin
            )
    return {
        "rule": rule,
        "rival": rival,
        "metric": metric,
        "fee": fee,
        "mean": avg,
        "reference": mu + avg,
        "gain": mu,
        "wins": int((spread > 1e-9).sum()),
        "case_gain": spread.tolist(),
        "selections": chosen,
        "interval": [lower, upper],
        "checks": checks,
        "pass": None if dev else all(checks.values()),
    }


def verdict(plans, motions, keys, dev, quality, early=False):
    result = {}
    for title, bank in [("known", method.SURFACES), ("rail", ("rail",))]:
        current = {}
        group = [v for v in quality if v["surface"] in bank]
        alignment = (
            max(v["early_tip_mm" if early else "max_tip_mm"] for v in group),
            None if early else max(v["accel_m_s2"] for v in group),
        )
        for label, primary, controls, metric, fee in (
            ("one_bit", PRIMARY, NO_ACTION, "regret_mm", 30),
            ("decision", PRIMARY, OTHER_ACTION, "regret_mm", 30),
            ("distance", PRIMARY, NO_ACTION, "regret_mm", 0),
            ("archive", PRIMARY, ("earlier_task",), "regret_mm", 30),
            ("archive_motion", MOTION, ("earlier_bit",), "mm", -1),
            ("purpose", PRIMARY, ("corrected_blind",), "regret_mm", 30),
            ("motion_question", PRIMARY, ("corrected_motion",), "regret_mm", 30),
            ("movement", MOTION, NO_ACTION, "mm", -1),
            ("response", MOTION, OTHER_MOTION, "mm", -1),
            ("structure", MOTION, tuple(h + "_bit" for h in method.SURFACES), "mm", -1),
        ):
            current[label] = comparison(
                plans if fee >= 0 else motions,
                keys,
                primary,
                controls,
                metric,
                fee,
                bank,
                dev,
                alignment,
            )
        result[title] = current
    return result


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def evaluate(root, base, dev):
    report = root / "results"
    if report.exists():
        raise ValueError("Score already started. Preserve the previous report")
    start = run.clock()
    keys = verify_outputs(root, base, dev)
    costs = []

    def add(k, h, phase, r):
        costs.append({"case": k, "surface": h, "phase": phase, **r})

    add("all", "all", "prepare", read(root / "inputs.json")["cost"])
    add("all", "all", "fit", read(root / "issued.json")["fit"])
    for spec in run.simulation.specimens(*run.earlier.TEST):
        for h in method.SURFACES:
            r = run.library.verify(base, spec, h)
            add(f"training-{spec.idx:03d}", h, "matched_generation", r["cost"])
            old = read(base / "oracle" / f"{spec.idx:03d}" / h / "index.json")["cost"][
                "generator"
            ]
            add(
                f"training-{spec.idx:03d}",
                h,
                "earlier_generation",
                {
                    "cpu_s": old["cpu_s"],
                    "child_s": old["engine_cpu_s"],
                    "wall_s": old["wall_s"],
                },
            )
    plans = []
    motions = []
    quality = []
    old_plans = []
    old_motions = []
    disagreement = []
    archive = run.build_prior(base)
    for k in keys:
        t = run.trials(root, k)
        receipt = read(root / "forecast" / (k + ".json"))
        add(k, "all", "forecast", receipt["cost"])
        # Regenerate using the masked inputs and training library only.
        # Every trajectory, probability and decision must match before scoring.
        bundle = {name: (doc, x, h) for name, doc, x, h in method.predict(t, archive)}
        for name, (doc, _, _) in bundle.items():
            if doc != receipt["outputs"][name]:
                raise ValueError("Different prediction or policy on replay")
        disagreement.append(
            {
                "case": k,
                **{
                    name: v[0]["event_disagreement"]
                    for name, v in bundle.items()
                    if "event_disagreement" in v[0]
                },
            }
        )
        for s in SUPPORTS:
            home = root / "reference" / k / s
            log = read(home / "receipt.json")
            add(k, s, "driven", log["driven"])
            add(k, s, "earlier", log["early"])
            with np.load(home / "motion.npz", allow_pickle=False) as r:
                x, f, e = r["xyz"], r["force"], r["tracking"]
                old, flag, command = (
                    r["early_xyz"],
                    r["early_force"],
                    r["early_tracking"],
                )
                np.testing.assert_array_equal(x[:, :2], old[:, :2])
            if x.shape != (9, 161, 13, 3) or f.shape != e.shape or f.shape != (9, 161):
                raise ValueError("Invalid reference")
            np.testing.assert_allclose(
                x[:, :2], np.stack([c.start for c in t]), atol=1e-10, rtol=0
            )
            quality.append(
                {
                    "case": k,
                    "surface": s,
                    "max_tip_mm": float(e.max() * 1000),
                    "force_N": float(f.max()),
                    "accel_m_s2": log["accel_m_s2"],
                    "early_tip_mm": float(command.max() * 1000),
                    "early_events": int((flag[3:, 2:] > 0.005).sum()),
                    "change_mm": float(
                        np.linalg.norm(
                            x[3:, 2:, 2:12] - old[3:, 2:, 2:12], axis=-1
                        ).mean()
                        * 1000
                    ),
                    "event_flip": float(
                        np.mean((f[3:, 2:] > 0.005) != (flag[3:, 2:] > 0.005))
                    ),
                    "events": int((f[3:, 2:] > 0.005).sum()),
                }
            )
            for name, pred in bundle.items():
                a, b = policy_rows(k, s, name, pred, x, f)
                plans.extend(a)
                motions.extend(b)
                a, b = policy_rows(k, s, name, pred, old, flag)
                old_plans.extend(a)
                old_motions.extend(b)
        print("Verified and scored", k, flush=True)
    p = summarize(plans)
    m = summarize(motions)
    late = verdict(p, m, keys, dev, quality)
    ep, em = summarize(old_plans), summarize(old_motions)
    outcome = {"driven": late, "earlier": verdict(ep, em, keys, dev, quality, True)}
    add("all", "all", "score_and_replay", run.cost(start))
    report.mkdir()
    write(report / "plans.csv", p)
    write(report / "motion.csv", m)
    write(report / "quality.csv", quality)
    write(report / "earlier_plans.csv", ep)
    write(report / "earlier_motion.csv", em)
    write(report / "prior.csv", disagreement)
    write(report / "timing.csv", costs)
    # Per-task and per-action numbers stay available locally for verification.
    write(root / "tasks.csv", plans)
    write(root / "actions.csv", motions)
    dump(report / "verdict.json", outcome)
    dump(
        report / "receipt.json",
        {
            "development": dev,
            "methods": run.fingerprints(),
            "archive": read(root / "inputs.json")["study"]["archive"],
            "issued": digest(root / "issued.json"),
            "outcomes": digest(root / "complete.json"),
            "count": len(keys),
            "tasks": len(plans),
            "trajectories": len(motions),
        },
    )
