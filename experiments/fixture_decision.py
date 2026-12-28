"""Finite reset decisions whose policies can be saved before scoring."""

from __future__ import annotations

import numpy as np

from forge.certify import compare
from forge.planning import best_probe, decide, robust_probe

COORDS = [
    (a, k, i, j)
    for a in range(3)
    for k in (65, 105, 145)
    for i in (3, 6, 9)
    for j in range(3)
]
TASKS = [(i, y, z) for i in (4, 6, 8) for y in (-65, 65) for z in (90, 155, 235)]
WIDTH = 6.0


def responses(x):
    """First three programs supply the possible low-bandwidth observations."""
    return np.asarray([x[a, :, k, i, j] for a, k, i, j in COORDS]) * 1.0e3


def target(t, task):
    i, y, z = task
    goal = t.start[1, i] * 1.0e3
    goal[1] += y
    goal[2] = z
    return goal


def costs(test, t, task):
    # Last 20 frames of the six action options, millimetres.
    i = task[0]
    return np.linalg.norm(test[:, :, -20:, i] * 1.0e3 - target(t, task), axis=-1).mean(
        axis=2
    )


def likelihood(x, cut):
    return np.clip(0.5 + (x - cut) / (2 * WIDTH), 0.0, 1.0)


def policy(prior, loss, k, th, x):
    p = likelihood(x[k], th)

    def branch(q):
        w = prior * q
        if w.sum() < 1.0e-12:
            w = prior
        return decide(w, loss)[0]

    return [int(k), float(th), branch(1 - p), branch(p)]


def guarded_policy(w, loss, u):
    """Use one comparator, even when BLAS and a scalar sum break ties differently."""
    guarded = compare(w, loss, u, noise=WIDTH, bias=12.0, error=4.0, contamination=0.10)
    base = guarded["base"]
    if w @ loss[base] - min(loss @ w) > 1.0e-8:
        raise ValueError("Constant action is not an expected-risk minimizer")
    fallback = [0, 0.0, base, base]
    if guarded["index"] >= 0:
        fallback = [
            guarded["index"],
            guarded["threshold"],
            guarded["no"],
            guarded["yes"],
        ]
    # Re-evaluate the committed policy directly, including the sign of the
    # adversarial perturbation for both branches of this precise comparator.
    j, th, a, b = fallback
    gap = loss + 4.0 - np.maximum(0.0, loss[base] - 4.0)
    gap[base] = 0.0
    q = np.maximum(
        *[
            gap[a] + likelihood(u[j] + bias, th) * (gap[b] - gap[a])
            for bias in (-12.0, 12.0)
        ]
    )
    worst = 0.9 * (q @ w / w.sum()) + 0.1 * q.max()
    if abs(worst + guarded["gain"]) > 1.0e-8:
        raise ValueError("The exported policy has a different worst-case excess")
    return {
        "none": base,
        "guarded": fallback,
        "abstain": int(guarded["index"] < 0),
        "lower_bound_mm": guarded["gain"],
    }


def prepare_plans(pred, t):
    # Has no observations, contacts, identity, hidden fixture or outcomes.
    u = responses(pred)
    w = np.ones(u.shape[1]) / u.shape[1]
    max_spread = int(np.argmax(u.std(1)))
    plans = []
    for task in TASKS:
        loss = costs(pred[3:], t, task)
        k, th, saving, _ = best_probe(w, loss, u, WIDTH)
        nominal = policy(w, loss, k, th, u)
        i, b, robust, no, yes = robust_probe(w, loss, u, WIDTH, 12.0)
        protected = guarded_policy(w, loss, u)
        menu = [policy(w, loss, j, float(v.mean()), u) for j, v in enumerate(u)]
        plans.append(
            {
                "task": list(task),
                **protected,
                "nominal": nominal,
                "robust": [i, b, no, yes],
                "forecast_mm": saving,
                "worst_bias_mm": robust,
                "spread": menu[max_spread],
                "random": menu,
            }
        )
    return plans


def score_plans(plans, t, actual, mean):
    z = responses(actual[:, None])[:, 0]
    result = []
    for rec in plans:
        task = tuple(rec["task"])
        true = costs(actual[3:, None], t, task)[:, 0]
        full = int(np.argmin(costs(mean[:, None], t, task)[:, 0]))
        oracle = float(true.min())

        def regret(entry, true=true, oracle=oracle):
            k, th, no, yes = entry
            p = likelihood(z[k], th)
            return float((true[yes] - oracle) * p + (true[no] - oracle) * (1 - p))

        row = {
            name: regret(rec[name])
            for name in ("nominal", "robust", "spread", "guarded")
        }
        row.update(
            marker=task[0],
            abstain=rec["abstain"],
            prior_lower_bound_mm=rec["lower_bound_mm"],
            dy_mm=task[1],
            z_mm=task[2],
            oracle_mm=oracle,
            none=float(true[rec["none"]] - oracle),
            random=float(np.mean([regret(v) for v in rec["random"]])),
            full=float(true[full] - oracle),
            prior_forecast_mm=rec["forecast_mm"],
            prior_worst_bias_mm=rec["worst_bias_mm"],
        )
        result.append(row)
    return result
