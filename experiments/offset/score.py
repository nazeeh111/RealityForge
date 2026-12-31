"""Score after every query, shape and response is committed."""

from __future__ import annotations

import numpy as np

from benchmarks.io import digest, read
from experiments.clearance.score import standards, write

from . import method as m
from . import rig, run

ALL_NAMES = tuple(
    f"{a}_{b}"
    for a in m.MODELS
    for b in m.POLICIES
    if not (a == "mechanics" and b == "matched")
)
SMALL = tuple(t for t in ALL_NAMES if t.endswith(("_none", "_one")))
TWO = tuple(t for t in ALL_NAMES if t not in SMALL and t != m.FULL)
TARGETS = {
    "one": (SMALL, "mm"),
    "no_readings": (tuple(t for t in SMALL if t.endswith("_none")), "mm"),
    "two": (TWO, "mm"),
    "paired_zero": (("mechanics_independent",), "mm"),
    "zero_reading": (tuple(t for t in ALL_NAMES if t.endswith("_reset")), "mm"),
    "mean_design": (("mechanics_mean_pair",), "mm"),
    "contrast": (("mechanics_difference",), "mm"),
    "script": (("mechanics_fixed",), "mm"),
    "model": (("empirical_matched", "blend_matched"), "mm"),
    "camera": (SMALL, "outside"),
    "camera_pair": (TWO, "outside"),
}
GROUPS = {
    "all": rig.MODES,
    "absent": ("absent",),
    "rails": ("minus", "plus"),
    "stress": ("ball",),
}
COLUMNS = (
    "mm",
    "edge_mm",
    "change_mm",
    "late_mm",
    "peak_mm",
    "brier",
    "outside",
    "hits",
    "false",
    "miss",
)


def quality_summary(keys, metrics, checks, dev):
    row = {(r["case"], r["side"], r["rule"]): r for r in metrics}
    draws = (
        None
        if dev
        else np.random.default_rng(116844).multinomial(24, [1.0 / 24] * 24, 20000) / 24
    )
    out = {}
    for group, subset in GROUPS.items():
        valid = all(
            standards(q)
            for q in checks
            if q["stage"] != "reference" or q["side"] in subset
        )
        local = {}

        def v(name, f, span=subset):
            return np.array([np.mean([row[k, h, name][f] for h in span]) for k in keys])

        for test, (rivals, field) in TARGETS.items():
            roster = sorted(rivals)
            x = v(m.FULL, field)
            gains = np.column_stack([v(a, field) - x for a in roster])
            means = gains.mean(0)
            j = int(np.argmin(means))
            other = roster[j]
            gain = float(means[j])
            before = float(v(other, field).mean())
            wins = int(np.count_nonzero(gains[:, j] > 1.0e-9))
            ci = None
            frequencies = {}
            if draws is not None:
                z = draws @ gains
                ci = np.quantile(z.min(1), [0.025, 0.975]).tolist()
                frequencies = dict(
                    zip(
                        roster,
                        np.bincount(z.argmin(1), minlength=len(roster)).tolist(),
                        strict=True,
                    )
                )
            tests = {
                "absolute": gain >= (1.0 if field == "mm" else 0.05),
                "relative": gain >= 0.1 * before,
                "wins": wins >= 16,
                "interval": ci is not None and ci[0] > 0.0,
                "numerics": valid,
            }
            for key, tolerance in [
                ("edge_mm", 0.25),
                ("change_mm", 0.25),
                ("brier", 0.02),
            ]:
                tests[key] = float((v(m.FULL, key) - v(other, key)).mean()) <= tolerance
            local[test] = {
                "field": field,
                "reference": other,
                "before": before,
                "mean": float(x.mean()),
                "gain": gain,
                "wins": wins,
                "interval": ci,
                "rivals": frequencies,
                "conditions": tests,
                "pass": None if dev else all(tests.values()),
            }
        out[group] = local
    return out


def losses(b, x, events):
    """A scalar score for each possible nonempty survivor set."""
    subsets = ((np.arange(1, 8)[:, None] >> np.arange(3)) & 1).astype(float)
    w = subsets / subsets.sum(1, keepdims=True)
    err = np.einsum("ih,hatjk->iatjk", w, b.target) - 1000 * x[None, 3:, 2:, 2:12]
    pred = np.einsum("ih,hat->iat", w, b.flag)
    label = events[None, 3:, 2:]
    norm = np.linalg.norm(err, axis=-1)

    def mean(v):
        return v.mean(tuple(range(1, v.ndim)))

    binary = pred >= 0.5
    columns = [
        mean(norm),
        mean(np.linalg.norm(np.diff(err, axis=3), axis=-1)),
        mean(np.linalg.norm(err[:, :, 10:] - err[:, :, :-10], axis=-1)),
        mean(norm[:, :, -40:]),
        norm.max((2, 3)).mean(1),
        mean((pred - label) ** 2),
        mean(norm[:, :, 79:, [2, 4, 6]] > 8.0),
        (binary & label).sum(-1).mean(1),
        (binary & ~label).sum(-1).mean(1),
        (~binary & label).sum(-1).mean(1),
    ]
    return np.column_stack(columns)


def by_answer(key, h, b, probe, truth, loss):
    target = rig.MODES.index(h) if h in rig.MODES else None
    for rule in m.POLICIES:
        if b.name == "mechanics" and rule == "matched":
            continue
        q = list(m.query(b, probe, rule))
        r = {
            "case": key,
            "side": h,
            "rule": b.name + "_" + rule,
            "first": q[0] if q else -1,
            "second": q[1] if len(q) > 1 else -1,
        }
        disparity = np.zeros((2, 3))
        if not q:
            keep = np.ones((len(m.PERTURBATION), 3), bool)
        else:
            estimate = b.signals[q]
            actual = truth[q]
            disparity[: len(q)] = actual[:, None] - estimate
            keep = m.memberships(estimate, actual + m.PERTURBATION[:, : len(q)], rule)
        for u, d in enumerate(disparity.ravel()):
            r["gap" + str(u)] = float(d)
        mask = keep.astype(int) @ np.array([1, 2, 4])
        counts = np.bincount(mask, minlength=8)
        for i, n in enumerate(counts):
            r[f"set{i}"] = int(n)
        number = keep.sum(1)
        r["reject"] = float((number == 0).mean())
        r["ambiguous"] = float((number > 1).mean())
        r["wrong_unique"] = float(
            ((number == 1) & (~keep[:, target] if target is not None else True)).mean()
        )
        r["retain"] = None if target is None else float(keep[:, target].mean())
        r["correct"] = (
            None if target is None else float((keep[:, target] & (number == 1)).mean())
        )
        if rule in ("one", "joint", "fixed", "matched") and target is not None:
            yes, isolated = m.guaranteed(estimate, actual, target)
            r["all_errors"] = int(yes)
            r["unique_all"] = int(isolated)
        else:
            r["all_errors"] = r["unique_all"] = None
        # A contradictory reading is counted as a rejection and scored
        # at the unconditioned mean. No case exits the denominator.
        scores = loss[np.where(mask == 0, 7, mask) - 1].mean(0)
        r.update(dict(zip(COLUMNS, scores.tolist(), strict=True)))
        yield r


def score(root, dev):
    destination = root / "results"
    if destination.exists():
        raise ValueError("Preserve earlier scores")
    start = rig.clock()
    keys = run.boundary(root, dev)
    source = run.sign(root, dev)
    issued = digest(root / "issued.json")
    truth = run.base(root, dev, True)
    reference = digest(truth / "complete.json")
    archive = m.train()
    quality, rows, breakdown, costs, queries, designs = [], [], [], [], [], []

    def time(stage, k, h, value):
        costs.append({"stage": stage, "case": k, "side": h, **value})

    def record(stage, k, h, doc):
        time(stage, k, h, doc["cost"])
        quality.append({"stage": stage, "case": k, "side": h, **doc["quality"]})

    time("prepare", "all", "all", read(root / "inputs.json")["cost"])
    time("fit", "all", "all", read(root / "issued.json")["fit"])
    for path, meta in rig.history().items():
        k, h = path.split("/")
        record("archive", k, h, rig.scene.completed(rig.source() / path, meta))
    for hold, label in [(False, "nominal"), (True, "reference")]:
        for (k, h), doc in run.verify_sim(root, dev, hold).items():
            record(label, k, h, doc)
    for k in keys:
        t = rig.scene.paired.trials(root, k)
        plans = list(m.produce(t, run.base(root, dev, False) / k, archive))
        doc = read(root / "issued" / (k + ".json"))
        if [a.commit() for a in plans] != doc["models"] or digest(
            root / "issued" / (k + ".json")
        ) != read(root / "issued.json")["commitments"][k]:
            raise ValueError("Uncommitted forecast")
        time("issue", k, "all", doc["cost"])
        probes = plans[0].plans["joint"]["indices"]
        for a in plans:
            xy = a.target
            d = np.sqrt(
                np.sum((xy[:, None] - xy[None, :]) ** 2, axis=-1).mean((2, 3, 4))
            )
            proxy = m.proxy(xy)
            designs.append(
                {
                    "case": k,
                    "estimator": a.name,
                    **{
                        f"delta{i}_{s}": float(a.signals[i, s] - a.signals[i, 0])
                        for i in range(18)
                        for s in (1, 2)
                    },
                    **{
                        f"gap{i}{j}": float(d[i, j])
                        for i, j in ((0, 1), (0, 2), (1, 2))
                    },
                    **{
                        f"loss{i}_{j}": float(proxy[i, j])
                        for i in range(3)
                        for j in range(1, 8)
                    },
                }
            )
            for typ, value in a.plans.items():
                i = value["indices"]
                queries.append(
                    {
                        "case": k,
                        "estimator": a.name,
                        "rule": typ,
                        "first": i[0],
                        "second": i[1] if len(i) > 1 else -1,
                        **{
                            v: value.get(v)
                            for v in (
                                "before",
                                "diameter",
                                "remaining",
                                "radius",
                                "estimate",
                            )
                        },
                    }
                )
        for h in rig.ALL:
            x, contact = m.extract(truth / k / h)
            for b in plans:
                costs_by_mask = losses(b, x, contact)
                for j, v in enumerate(costs_by_mask):
                    breakdown.append(
                        {
                            "case": k,
                            "side": h,
                            "estimator": b.name,
                            "set": j + 1,
                            **dict(zip(COLUMNS, v.tolist(), strict=True)),
                        }
                    )
                sensor = np.r_[m.scalars(x), 1000 * t[0].start[1, 6, 1:]]
                rows.extend(by_answer(k, h, b, probes, sensor, costs_by_mask))
        print("Checked predictions", k, flush=True)
    verdict = quality_summary(keys, rows, quality, dev)
    if (
        source != run.sign(root, dev)
        or issued != digest(root / "issued.json")
        or reference != digest(truth / "complete.json")
        or keys != run.boundary(root, dev)
    ):
        raise ValueError("Changed inputs during scoring")
    time("score", "all", "all", rig.cost(start))
    write(
        destination,
        {
            "motion.csv": rows,
            "subsets.csv": breakdown,
            "quality.csv": quality,
            "timing.csv": costs,
            "queries.csv": queries,
            "designs.csv": designs,
            "verdict.json": verdict,
            "receipt.json": {
                "method": run.freeze(),
                "dev": dev,
                "cases": len(keys),
                "history": digest(rig.source() / "complete.json"),
                **source,
                "predictions": issued,
                "reference": reference,
            },
        },
    )
