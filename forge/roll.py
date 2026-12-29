"""Camera decisions with an unknown axial roll shared across future ticks.

Analytic interval maxima, deterministic one-bit design and a pure lookup
policy. This module accepts no reference trajectory or measurement loader.
Positions are metres. Scalar offsets are mm, loss is squared distance in mm².
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Profile:
    # Squared distance at time i is c_i + a_i cos(phi) + b_i sin(phi).
    c: np.ndarray
    a: np.ndarray
    b: np.ndarray
    start: int

    def __post_init__(self):
        if (
            self.c.ndim != 1
            or self.c.size < 1
            or self.c.size > 900
            or self.c.shape != self.a.shape
            or self.c.shape != self.b.shape
            or not np.isfinite([self.c, self.a, self.b]).all()
        ):
            raise ValueError("Expected 1–900 finite station profiles")
        # For each ordered time pair, include the interior maximum if
        # present. Otherwise one of the endpoints attains the maximum.
        u = self.a[:, None] - self.a[None, :]
        v = self.b[:, None] - self.b[None, :]
        r, s = np.nonzero(u >= 0)
        self.rows = r
        self.angle = np.arctan2(v[r, s], u[r, s])
        self.peak = self.c[r] - self.c[s] + np.hypot(u[r, s], v[r, s])

    def loss(self, phi):
        return self.c + self.a * math.cos(phi) + self.b * math.sin(phi)

    def excess(self, phi):
        loss = self.loss(phi)
        return loss - loss.min()

    def regrets(self, lo, hi):
        if not -math.pi / 2 <= lo <= hi <= math.pi / 2:
            raise ValueError("Expected an interval of signed rolls within ±90 degrees")
        result = np.maximum(self.excess(lo), self.excess(hi))
        inside = (self.angle > lo) & (self.angle < hi)
        np.maximum.at(result, self.rows[inside], self.peak[inside])
        return result

    def option(self, lo, hi):
        r = self.regrets(lo, hi)
        k = int(np.argmin(r))
        return {
            "index": k + self.start,
            "bound_mm2": float(r[k]),
            "interval": [float(lo), float(hi)],
        }

    def design(self, radius_mm, half_angle=math.pi / 9, error_mm=3.0, steps=20):
        """Minimize worst regret with a comparison on an earlier projection.

        If the true scalar lies within error_mm of radius_mm*sin(phi),
        the reported bit limits the possible rolls to the stated interval.
        The bound assumes exactly the postulated future shapes.
        """
        if (
            not 0 <= radius_mm < 1.0e6
            or not 0 < half_angle < math.pi / 2
            or not 0 <= error_mm < 1.0e6
            or type(steps) is not int
            or not 1 <= steps <= 40
        ):
            raise ValueError(
                "Check radius, half angle, error bound and bisection count"
            )
        h = half_angle
        full = self.regrets(-h, h)
        nominal = int(np.argmin(self.loss(0)))
        base = self.option(-h, h)
        limit = radius_mm * math.sin(h)

        def pair(q):
            if error_mm >= limit:
                low = high = base
            else:
                low = self.option(-h, math.asin(min(limit, q + error_mm) / radius_mm))
                high = self.option(math.asin(max(-limit, q - error_mm) / radius_mm), h)
            return {
                "threshold_mm": float(q),
                "low": low,
                "high": high,
                "bound_mm2": max(low["bound_mm2"], high["bound_mm2"]),
            }

        sign = best = pair(0.0)
        gap = 0.0
        if limit > error_mm:
            left, right = error_mm - limit, limit - error_mm
            for _ in range(steps):
                mid = (left + right) * 0.5
                trial = pair(mid)
                if trial["bound_mm2"] < best["bound_mm2"]:
                    best = trial
                if trial["low"]["bound_mm2"] > trial["high"]["bound_mm2"]:
                    right = mid
                else:
                    left = mid
            slope = 2 * float(np.hypot(self.a, self.b).max())
            gap = slope * (right - left) / (radius_mm * math.cos(h))
        # Include the no-query alternative, even at floating-point ties.
        choose = best if best["bound_mm2"] < base["bound_mm2"] else None
        return {
            "nominal": {
                "index": self.start + nominal,
                "bound_mm2": float(full[nominal]),
            },
            "guard": base,
            "sign": sign if limit > error_mm else None,
            "optimized": choose,
            "precision_mm2": gap,
            "half_angle": h,
            "error_mm": error_mm,
            "radius_mm": radius_mm,
        }


def station(t, x, vertex, goal, start=50, **options):
    """Compute every branch of a policy without any tip observations."""
    arm = next((chain for chain in t.chains[1:] if vertex in chain[1:]), None)
    if (
        arm is None
        or not 3 <= start < len(x)
        or x.shape != (*t.driver.shape[:2], 3)
        or not np.isfinite(x).all()
        or np.shape(goal) != (3,)
        or not np.isfinite(goal).all()
    ):
        raise ValueError(
            "Choose a side-arm marker and a valid future observation window"
        )
    root = arm[0]
    tangent = x[:, root + 1] - x[:, root - 1]
    length = np.linalg.norm(tangent, axis=1)
    if length.min() < 1.0e-9:
        raise ValueError("No attachment tangent")
    t0 = tangent / length[:, None]
    v = (x[:, vertex] - x[:, root]) * 1000
    s = np.cross(t0, v)
    r = np.cross(s, t0)
    center = (x[:, vertex] - goal) * 1000 - r

    def dot(a, b):
        return (a[start:] * b[start:]).sum(1)

    profile = Profile(
        dot(center, center) + dot(r, r), 2 * dot(center, r), 2 * dot(center, s), start
    )
    j = start - 1
    radius = float(np.linalg.norm(s[j]))
    axis = s[j] / radius if radius > 1e-9 else np.zeros(3)
    if radius <= 1e-9:
        radius = 0.0
    return {
        "start": start,
        "goal": np.asarray(goal).tolist(),
        "vertex": vertex,
        "query": {"frame": j, "axis": axis.tolist(), "origin": x[j, vertex].tolist()},
        **profile.design(radius, **options),
    }


def select(policy, mode, bit=None):
    """A deployed decision consumes at most one bit."""
    if mode not in ("nominal", "guard", "optimized", "sign"):
        raise ValueError("Unknown scheduling rule")
    query = policy[mode]
    if query is None:
        return policy["guard"]["index"]
    if "index" in query:
        return query["index"]
    if type(bit) is not bool:
        raise ValueError("Expected a high or low reading")
    return query["high" if bit else "low"]["index"]
