"""Independent comparison with a dense barrier method on unrounded residuals.

Use this optional check on short recordings. The signed pair optimizer and
its integer certificate play no role in computing the comparison value.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from forge.endpoint_lab import boundary
from forge.lab import replay
from forge.witness import verify
from forge.world import Model, Trial, solve


def minimize(raw):
    """Minimize the radius of an axis-aligned box containing mixed errors.

    raw is samples x coordinates x models, in mm. Eliminate the last weight.
    Follow the log-barrier path with damped Newton steps. Unlike the witness
    algorithm this works on the complete system of signed inequalities.
    """
    n, dim, k = raw.shape
    if (
        dim != 3
        or not 1 <= k <= 13
        or n == 0
        or n > 25000
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Use 1–25,000 free positions and at most 13 forecasts")
    # Unknowns: k-1 weights, three shifts and the maximum absolute error.
    matrix = np.zeros((6 * n + k, k + 3))
    rhs = np.zeros(len(matrix))
    for a, sign in enumerate([1.0, -1.0]):
        group = slice(a * n * 3, (a + 1) * n * 3)
        matrix[group, : k - 1] = sign * (raw[:, :, :-1] - raw[:, :, -1:]).reshape(
            n * 3, k - 1
        )
        matrix[group, k - 1 : k + 2] = sign * np.tile(np.eye(3), (n, 1))
        matrix[group, -1] = -1
        rhs[group] = -sign * raw[:, :, -1].ravel()
    matrix[-k:-1, : k - 1] = -np.eye(k - 1)
    matrix[-1, : k - 1] = 1
    rhs[-1] = 1
    x = np.zeros(k + 3)
    x[: k - 1] = 1.0 / k
    x[-1] = 1 + np.max(abs(raw))
    scale = len(matrix) / x[-1]
    cost = np.zeros_like(x)
    cost[-1] = 1.0
    # The central path duality gap is m/scale at the exact minimizer.
    # This numerical cross-check itself is not used as a certificate.
    while True:
        for _ in range(55):
            slack = rhs - matrix @ x
            if slack.min() <= 0:
                raise ValueError("Lost feasibility")
            jac = matrix / slack[:, None]
            grad = jac.sum(0) + scale * cost
            hess = jac.T @ jac
            step = np.linalg.solve(hess + 1e-11 * np.eye(k + 3), -grad)
            slope = grad @ step
            if -slope < 1.0e-8:
                break
            dist = jac @ step
            alpha = min(1.0, 0.98 / max(1e-24, float(dist.max())))
            for _ in range(32):
                if (
                    scale * alpha * step[-1] - np.log1p(-alpha * dist).sum()
                    <= 0.02 * alpha * slope
                ):
                    break
                alpha *= 0.5
            if alpha < 1e-15:
                break
            x += alpha * step
        if len(matrix) / scale < 1e-5:
            break
        scale *= 8.0
    weights = np.r_[x[: k - 1], 1.0 - x[: k - 1].sum()]
    # Recenter each axis separately after solving, avoiding barrier bias.
    return float(np.ptp(raw @ weights, axis=0).max() / 2)


def compare(case):
    data = verify(case)
    session = case["session"]
    t = Trial.parse(session["trial"])
    w = session["world"]
    curves = [solve(Model.parse(m["model"]), boundary(t, m))[0] for m in w["members"]]
    if w.get("drift") or w.get("correction"):
        curves.append(replay(session)[1])
    raw = (
        np.stack(curves, axis=-1) - np.asarray(session["observation"])[..., None]
    ) * 1000.0
    table = raw[data.tick, data.mark]
    for rec in [case["report"]["full"], *case["report"]["without"]]:
        value = minimize(table[data.mark != rec["drop"]])
        lo, hi = rec["lower_um"] / 1000.0, rec["upper_um"] / 1000.0
        print(
            f"drop {rec['drop']:2d}   {lo:.3f}  <=  {value:.6f}  <=  {hi:.3f}",
            flush=True,
        )
        if not lo - 1e-7 <= value <= hi + 1e-7:
            raise ValueError(
                "Independent optimization disagrees with certified interval"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    compare(json.loads(parser.parse_args().path.read_text()))
