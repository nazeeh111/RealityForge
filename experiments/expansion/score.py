"""Join the committed forecasts to complete reset sequences."""

from __future__ import annotations

from collections import Counter

import numpy as np

from benchmarks.io import digest, read
from experiments.clearance.score import standards, write
from experiments.offset import method as archived
from experiments.offset.score import COLUMNS

from . import lab, run
from . import method as m

OLD = (*m.OLD, "interpolate")
FAMILIES = {"sphere": ("ball",), "familiar": lab.old.MODES, "all": lab.old.ALL}
TESTS = {
    "old": (OLD, "mm"),
    "retune": (("stiff", "material", "interpolate", "fallback"), "mm"),
    "both": (("pooled", "pooled_set"), "mm"),
    "matched": (("fallback",), "mm"),
    "ignore_reading": (("unconditional", "sphere_mean"), "mm"),
    "no_challenge": (("sphere_fit",), "mm"),
    "always_center": (("center",), "mm"),
    "unresolved": (("cautious",), "mm"),
    "one_axis": (("vertical", "lateral"), "mm"),
    "earlier": (("early", "middle"), "mm"),
    "spread": (("disagreement",), "mm"),
    "camera": (OLD, "outside"),
    "camera_both": (("pooled", "pooled_set"), "outside"),
}


def distances(actual, options):
    """Guaranteed lower and constructive upper bounds on distance to a hull.

    Each column is a separate point in space-time. At any iterate the most
    favorable signed projection lower-bounds the distance. The iterate itself
    belongs to the hull. We do not need convergence to use either bound.
    """
    error = (options - actual).reshape(len(options), -1, 3)
    outer = np.maximum(0, np.maximum(error.min(0), -error.max(0)))
    box = np.linalg.norm(outer, axis=1)
    lower = box.copy()
    z = error.mean(0)

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    columns = np.arange(len(z))
    for _ in range(8):
        extreme = np.einsum("kij,ij->ki", error, z).argmin(0)
        vertex = error[extreme, columns]
        length = np.linalg.norm(z, axis=1)
        lower = np.maximum(lower, dot(vertex, z) / np.maximum(length, 1e-12))
        direction = vertex - z
        alpha = -dot(z, direction) / np.maximum(dot(direction, direction), 1e-24)
        z += np.clip(alpha, 0, 1)[:, None] * direction
    upper = np.linalg.norm(z, axis=1)
    if not (lower <= upper + 1.0e-8).all():
        raise ValueError("Invalid projection bounds")
    return tuple(float(np.mean(a)) for a in (box, lower, upper))


def loss(y, p, x, label):
    err = y - x
    norm = np.linalg.norm(err, axis=-1)
    binary = p >= 0.5
    values = [
        norm.mean(),
        np.linalg.norm(np.diff(err, axis=2), axis=-1).mean(),
        np.linalg.norm(err[:, 10:] - err[:, :-10], axis=-1).mean(),
        norm[:, -40:].mean(),
        norm.max((1, 2)).mean(),
        np.square(p - label).mean(),
        (norm[:, 79:, [2, 4, 6]] > 8).mean(),
        (binary & label).sum(1).mean(),
        (binary & ~label).sum(1).mean(),
        (~binary & label).sum(1).mean(),
    ]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite score")
    return np.asarray(values)


def measures(data):
    return dict(zip(COLUMNS, data.tolist(), strict=True))


def segment_gap(g):
    """Minimize the maximum axis error on the three calibrated segments."""
    best = np.inf
    for a, b in zip(g[:3], g[3:6], strict=True):
        delta = b - a
        # Endpoints and intersections of the four signed affine functions.
        values = [0.0, 1.0]
        for direction in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]):
            slope = delta @ direction
            if slope:
                values.append(np.clip(-(a @ direction) / slope, 0, 1))
        best = min(
            best, float(np.min(np.max(np.abs(a + np.outer(values, delta)), axis=1)))
        )
    return best


def assess(k, h, b, x, f, rows):
    key = {"case": k, "side": h}
    gaps = m.sense(x)[:, None] - b.signal
    truth = x[3:, 2:, 2:12] * 1000
    flag = f[3:, 2:]
    main = gaps[2]
    r = np.abs(main).max(1)
    scores = np.abs(main[None] + m.DELTA[:, None]).max(2)
    blocked = scores[:, m.FAMILIAR].min(1) > m.BOUND + m.EPS
    none = scores[:, m.PRIOR].min(1) > m.BOUND + m.EPS
    d = float(r[:3].min())
    summary = {
        **key,
        "gap_mm": d,
        "six_mm": float(r[:6].min()),
        "segment_mm": segment_gap(main),
        "reject_six": int((scores[:, :6].min(1) > m.BOUND + m.EPS).sum()),
        "sure_reject": int(d > m.BOUND + 4 + m.EPS),
        "sure_accept": int(d <= m.BOUND - 4 + m.EPS),
        "challenge": int(blocked.sum()),
        "unsupported": int(none.sum()),
        "query": b.diagnostic,
    }
    for name, ids in [
        ("material", m.RETUNE),
        ("all", np.r_[m.RETUNE, m.MEMORY, m.BLEND]),
    ]:
        vals = distances(truth, b.y[ids])
        for column, value in zip(("box", "lower", "upper"), vals, strict=True):
            summary[name + "_" + column] = value
    rows["checks"].append(summary)
    for j, arr in enumerate(gaps):
        # All sites allow independent verification of the disagreement control.
        rows["sensors"].append(
            {
                **key,
                "site": j,
                **{
                    f"{axis}{i}": float(arr[i, a])
                    for i in range(15)
                    for a, axis in enumerate("yz")
                },
            }
        )
    cache = {}
    for name in m.NAMES:
        site = m.site(name, b.diagnostic)
        counts = Counter(m.choose(gaps[site], name).tolist())
        total = np.zeros(len(COLUMNS))
        for mask, n in counts.items():
            if mask not in cache:
                cache[mask] = loss(*m.average(b, mask), truth, flag)
                rows["subsets"].append({**key, "mask": mask, **measures(cache[mask])})
            total += n * cache[mask]
        rows["motion"].append(
            {**key, "rule": name, "site": site, **measures(total / len(m.GRID))}
        )
    ids, weights = m.interpolate(main)
    total = np.zeros(len(COLUMNS))
    seen = {}
    for i, w, delta in zip(ids, weights, m.DELTA, strict=True):
        pair = tuple(map(int, delta))
        if pair not in seen:
            y = (1 - w) * b.y[i] + w * b.y[3 + i]
            p = (1 - w) * b.contact[i] + w * b.contact[3 + i]
            v = loss(y, p, truth, flag)
            rows["segments"].append(
                {
                    **key,
                    "dy": pair[0],
                    "dz": pair[1],
                    "mount": int(i),
                    "weight": float(w),
                    **measures(v),
                }
            )
            seen[pair] = v
        total += seen[pair]
    rows["motion"].append(
        {**key, "rule": "interpolate", "site": 2, **measures(total / len(m.GRID))}
    )


def conclusions(keys, rows, dev):
    points = {(r["case"], r["side"], r["rule"]): r for r in rows["motion"]}
    diag = {(r["case"], r["side"]): r for r in rows["checks"]}
    valid = all(standards(q) for q in rows["quality"])
    draws = (
        None
        if dev
        else np.random.default_rng(841017).multinomial(24, [1.0 / 24] * 24, 20000) / 24
    )
    result = {}
    for group, subset in FAMILIES.items():

        def v(name, column, span=subset):
            return np.array(
                [np.mean([points[k, h, name][column] for h in span]) for k in keys]
            )

        checks = [diag[k, h] for k in keys for h in subset]
        local = {
            a: sum(r[a] for r in checks)
            for a in ("sure_reject", "sure_accept", "challenge", "unsupported")
        }
        for test, (names, column) in TESTS.items():
            rivals = sorted(names)
            x = v(m.MAIN, column)
            gains = np.column_stack([v(n, column) - x for n in rivals])
            j = int(gains.mean(0).argmin())
            best = rivals[j]
            before = float(v(best, column).mean())
            gain = float(gains[:, j].mean())
            wins = int((gains[:, j] > 1.0e-9).sum())
            ci = (
                None
                if dev
                else np.quantile((draws @ gains).min(1), [0.025, 0.975]).tolist()
            )
            guard = {
                "absolute": gain >= (1.0 if column == "mm" else 0.05),
                "relative": gain >= 0.10 * before,
                "wins": wins >= 16,
                "interval": ci is not None and ci[0] > 0,
                "numerics": valid,
            }
            for key, tol in [("edge_mm", 0.25), ("change_mm", 0.25), ("brier", 0.02)]:
                guard[key] = float((v(m.MAIN, key) - v(best, key)).mean()) <= tol
            local[test] = {
                "field": column,
                "reference": best,
                "before": before,
                "mean": float(x.mean()),
                "gain": gain,
                "wins": wins,
                "interval": ci,
                "conditions": guard,
                "pass": None if dev else all(guard.values()),
            }
        for kind in ("material", "all"):
            bound = np.array(
                [np.mean([diag[k, h][kind + "_lower"] for h in subset]) for k in keys]
            )
            diff = bound - v(m.MAIN, "mm")
            local[kind + "_floor"] = {
                "mean": float(bound.mean()),
                "gain": float(diff.mean()),
                "wins": int((diff > 1e-9).sum()),
                "interval": None
                if dev
                else np.quantile(draws @ diff, [0.025, 0.975]).tolist(),
            }
        result[group] = local
    result["detection"] = (
        None
        if dev
        else valid
        and result["sphere"]["sure_reject"] >= 20
        and result["familiar"]["sure_accept"] >= 66
    )
    return result


def evaluate(root, dev):
    engine = lab.old
    target = root / "results"
    if target.exists():
        raise ValueError("Preserve existing scores")
    start = engine.clock()
    keys = run.inputs(root, dev)
    base = run.base(root, dev)

    def source():
        return {
            "method": run.freeze(),
            "dev": dev,
            "cases": len(keys),
            "history": digest(engine.source() / "complete.json"),
            "inputs": digest(root / "inputs.json"),
            "nominal": digest(base / "templates/complete.json"),
            "issued": digest(root / "committed.json"),
            "reference": digest(base / "outcomes/complete.json"),
        }

    receipt = source()
    rows = {
        k: []
        for k in (
            "effects",
            "timing",
            "quality",
            "sensors",
            "checks",
            "subsets",
            "segments",
            "motion",
        )
    }

    def cost(stage, k, h, data):
        rows["timing"].append({"stage": stage, "case": k, "side": h, **data})

    def record(stage, k, h, doc):
        cost(stage, k, h, doc["cost"])
        rows["quality"].append({"stage": stage, "case": k, "side": h, **doc["quality"]})

    cost("prepare", "all", "all", read(root / "inputs.json")["cost"])
    plans = read(root / "committed.json")
    cost("fit", "all", "all", plans["fit"])
    for path, meta in engine.history().items():
        k, h = path.split("/")
        record("archive", k, h, engine.scene.completed(engine.source() / path, meta))
    for hold in (False, True):
        for (k, stage, label), doc in run.simulations(root, dev, hold).items():
            record(stage, k, label, doc)
    archive = archived.train()
    roster = engine.scene.sim.specimens(*(lab.DEV if dev else run.TEST))
    for k, s in zip(keys, roster, strict=True):
        bank = m.forecast(base, k, run.trial(root, k), archive)
        file = root / "issued" / (k + ".json")
        doc = read(file)
        if plans["rows"][k] != digest(file) or doc["commitment"] != bank.stamp():
            raise ValueError("Unissued forecast")
        cost("issue", k, "all", doc["cost"])
        x, events = lab.load(base, s, lab.TRUTH)
        free = x[:, 3:, 2:, 2:12]
        effect = (
            np.linalg.norm(
                free[engine.ALL.index("ball")] - free[engine.ALL.index("absent")],
                axis=-1,
            )
            * 1000
        )
        for i, program in enumerate(lab.MOVES[3:]):
            rows["effects"].append(
                {
                    "case": k,
                    "move": program[0],
                    "mean_mm": float(effect[i].mean()),
                    "peak_mm": float(effect[i].max()),
                    "contact_frames": int(
                        events[engine.ALL.index("ball"), 3 + i, 2:].sum()
                    ),
                }
            )
        for h, y, flag in zip(engine.ALL, x, events, strict=True):
            assess(k, h, bank, y, flag, rows)
        print("Checked", k, flush=True)
    verdict = conclusions(keys, rows, dev)
    if source() != receipt or run.inputs(root, dev) != keys:
        raise ValueError("Changed study")
    cost("score", "all", "all", engine.cost(start))
    write(
        target,
        {
            **{a + ".csv": b for a, b in rows.items()},
            "verdict.json": verdict,
            "receipt.json": receipt,
        },
    )
