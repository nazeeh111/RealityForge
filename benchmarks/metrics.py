"""Metric definitions. Outcomes enter here, after forecasting."""

import math
import numpy as np
from forge.world import edges


def norm(x):
    return np.linalg.norm(x, axis=-1)


def mean_mm(x):
    return float(norm(x).mean() * 1000.0)


def trigger(trial):
    # Inspect the tip of the last side branch or the central trunk bead.
    chains = trial.chains
    index = chains[-1][-1] if len(chains) > 1 else chains[0][len(chains[0]) // 2]
    assert index in trial.free
    base = trial.start[1, index]
    chord = trial.start[1, trial.frame[1]] - trial.start[1, trial.frame[0]]
    chord[2] = 0
    sideways = np.array([-chord[1], chord[0], 0.0])
    sideways /= max(1.0e-9, norm(sideways))
    return index, base + sideways * 0.10 + np.array([0.0, 0.0, -0.04])


def station(trial, prediction, truth):
    i, goal = trigger(trial)
    k = min(len(truth) - 1, max(2, round(0.5 / trial.dt)))
    forecast = norm(prediction[k:, i] - goal)
    actual = norm(truth[k:, i] - goal)
    schedule = int(np.argmin(forecast))
    # A stopping rule with no access to future grip commands.
    hits = np.flatnonzero(forecast <= 0.07)
    live = int(hits[0]) if len(hits) else len(actual) - 1
    floor = trial.start[1, trial.free, 2].min() - 0.05
    clearance = lambda x: float(x[2:, trial.free, 2].min() - floor)
    return dict(
        trigger_mm=float(1000 * (actual[schedule] - actual.min())),
        online_mm=float(1000 * (actual[live] - actual.min())),
        trigger_frame=schedule + k,
        online_frame=live + k,
        oracle_mm=float(1000 * actual.min()),
        selected_mm=float(1000 * actual[schedule]),
        breach=int(clearance(truth) < 0),
        alarm=int(clearance(prediction) < 0),
        clearance_mm=1000 * abs(clearance(truth) - clearance(prediction)),
    )


def silhouette(x, pair):
    # Occupied 10 mm cells in a schematic x-z rendering. Samples on each
    # projected segment at < 5 mm. No rendering or RGB supervision.
    occupied = set()
    for a, b in pair:
        p, q = x[a, [0, 2]], x[b, [0, 2]]
        count = 1 + int(math.ceil(200 * norm(q - p)))
        dots = np.rint(100 * np.linspace(p, q, count)).astype(int)
        for i, j in dots:
            occupied.add((i, j))
            occupied.add((i + 1, j))
            occupied.add((i, j + 1))
            occupied.add((i + 1, j + 1))
    return occupied


def score(trial, predicted, y, visual=False):
    if not np.all(trial.driver[:, :, 0] == trial.driver[0, :, 0]):
        raise ValueError("The recorded score requires a fixed grip mask")
    if (
        predicted.shape != y.shape
        or not np.isfinite(predicted).all()
        or np.abs(predicted).max() > 10
    ):
        raise ValueError("Unavailable or unstable trajectory")
    free = trial.free
    u, v = edges(trial.chains).T
    # Exclude grip-only segments. Score the segment on the free side of
    # each imposed boundary. No label for friction, force or slip exists.
    fa, fb = np.isin(u, free), np.isin(v, free)
    active = fa | fb
    boundary = fa ^ fb
    q = predicted[2:]
    truth = y[2:]
    err = q[:, free] - truth[:, free]
    speed = max(1, round(0.1 / trial.dt))
    if speed >= len(err):
        raise ValueError("Need more than 0.1 seconds to estimate response")
    p = q[:, v] - q[:, u]
    r = truth[:, v] - truth[:, u]
    dot = np.sum(p[:, boundary] * r[:, boundary], axis=-1)
    lengths = np.maximum(1e-12, norm(p[:, boundary]) * norm(r[:, boundary]))
    angles = np.arccos(np.clip(dot / lengths, -1.0, 1.0))
    if not np.isfinite(angles).all() or not boundary.any():
        raise ValueError("Missing free side of grip")
    ix = trigger(trial)[0]
    full = norm(err)
    values = dict(
        mm=mean_mm(err),
        rmse_mm=float(np.sqrt(np.mean(full**2)) * 1000.0),
        p95_mm=float(np.quantile(full, 0.95) * 1000),
        worst_mm=float(full.max() * 1000),
        first_mm=mean_mm(err[:100]),
        late_mm=mean_mm(err[-100:]),
        tip_mm=mean_mm(q[:, ix] - truth[:, ix]),
        edge_mm=mean_mm((p - r)[:, active]),
        length_mm=float(1000 * np.abs(norm(p[:, active]) - norm(r[:, active])).mean()),
        boundary_deg=float(np.rad2deg(angles).mean()),
        response_mm=mean_mm(err[speed:] - err[:-speed]),
        **station(trial, predicted, y),
    )
    if visual:
        overlaps = []
        for f in np.linspace(2, len(y) - 1, 9, dtype=int):
            a = silhouette(predicted[f], edges(trial.chains)[active])
            b = silhouette(y[f], edges(trial.chains)[active])
            overlaps.append(len(a & b) / len(a | b))
        values["xz_iou"] = float(np.mean(overlaps))
    return values


def failure(reason):
    return dict(
        mm=1000.0, trigger_mm=1000.0, online_mm=1000.0, failure=str(reason)[:160]
    )


def summarize(rows, key, names):
    return np.array(
        [
            np.mean([r[key] for r in rows if r["object"] == s and key in r])
            if any(r["object"] == s and key in r for r in rows)
            else np.nan
            for s in names
        ]
    )


def decision(rows, names, method, rivals, expected, samples=10000, seed=20261227):
    """The primary gate on end grasps only. Re-select the best rival in every draw."""
    groups = {
        m: [r for r in rows if r["method"] == m and r["grip"] == "ends"]
        for m in [method, *rivals]
    }
    keys = sorted((r["object"], r["clip"]) for r in groups[method])
    if (
        not keys
        or keys != sorted(expected)
        or len(set(keys)) != len(keys)
        or set(o for o, _ in keys) != set(names)
        or not all(
            keys == sorted((r["object"], r["clip"]) for r in z) for z in groups.values()
        )
    ):
        raise ValueError("Decision requires paired, complete object rows")
    for records in groups.values():
        for r in records:
            if any(
                k not in r or not np.isfinite(r[k]) or r[k] < 0
                for k in ("mm", "trigger_mm")
            ):
                raise ValueError("Incomplete decision metrics")
            if "failure" in r and (r["mm"] != 1000 or r["trigger_mm"] != 1000):
                raise ValueError("Incorrect failure penalty")
    raw = {m: summarize(rs, "mm", names) for m, rs in groups.items()}
    trigger = {m: summarize(rs, "trigger_mm", names) for m, rs in groups.items()}
    mat = np.stack([raw[m] for m in rivals])
    if not np.isfinite(mat).all() or not np.isfinite(raw[method]).all():
        raise ValueError("Missing primary measurements")
    best = rivals[int(np.argmin(mat.mean(1)))]
    delta = raw[best] - raw[method]
    denominator = float(raw[best].mean())
    index = np.random.default_rng(seed).integers(len(names), size=(samples, len(names)))
    boot = mat[:, index].mean(-1).min(0) - raw[method][index].mean(1)
    ci = np.quantile(boot, [0.025, 0.975]).tolist()
    wins = int((delta > 0).sum())
    dif = float(delta.mean())
    frac = dif / max(denominator, 1e-12)
    change = float((trigger[method] - trigger[best]).mean())
    loo = {
        o: float(np.delete(mat, i, 1).mean(1).min() - np.delete(raw[method], i).mean())
        for i, o in enumerate(names)
    }
    checks = dict(
        absolute=dif >= 2.0,
        relative=frac >= 0.10,
        objects=wins >= 5,
        interval=ci[0] > 0.0,
        trigger=change <= 2.0,
    )
    return dict(
        primary=method,
        compared_with=list(rivals),
        best=best,
        object_reduction_mm=dict(zip(names, delta.tolist())),
        gain_mm=dif,
        relative=frac,
        ci=ci,
        wins=wins,
        trigger_increase_mm=change,
        leave_out_mm=loo,
        criteria=checks,
        passed=all(checks.values()),
    )
