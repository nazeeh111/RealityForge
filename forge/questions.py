"""Choose one binary measurement for a menu of outcomes or finite actions.

Each column is a possible world. A reading answers whether a noisy position
exceeds a chosen threshold. Units of the additive uniform half-width and the
positions must agree. Loss and trajectory units need not agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Choices:
    sites: np.ndarray
    cuts: np.ndarray
    high: np.ndarray
    mass: np.ndarray
    weights: np.ndarray

    @classmethod
    def build(cls, readings, width, weights=None):
        x = np.asarray(readings, dtype=float)
        if not (
            x.ndim == 2
            and 0 < len(x) <= 256
            and 1 <= x.shape[1] <= 64
            and np.isfinite(x).all()
            and np.isfinite(width)
            and width > 0
        ):
            raise ValueError("Expected finite readings by probe and by world")
        n = x.shape[1]
        w = np.ones(n) if weights is None else np.asarray(weights, float)
        if (
            w.shape != (n,)
            or not np.isfinite(w).all()
            or w.min() < 0
            or not 0 < w.sum() < np.inf
        ):
            raise ValueError("Invalid scenario weights")
        w = w / w.sum()
        # Risk is the sum of two pointwise minima of affine functions
        # between successive endpoints of the uniform noise intervals.
        cuts = np.sort(np.column_stack((x - width, x + width)), axis=1)
        high = np.clip(0.5 + (x[:, None] - cuts[:, :, None]) / (2 * width), 0.0, 1.0)
        high = high.reshape(-1, n) * w
        return cls(
            np.repeat(np.arange(len(x)), 2 * n), cuts.ravel(), high, high.sum(1), w
        )

    def posterior(self, index):
        p = self.high[index]
        pair = np.stack((self.weights - p, p))
        for i in (0, 1):
            total = pair[i].sum()
            pair[i] = self.weights if total < 1.0e-12 else pair[i] / total
        return pair

    def question(self, index):
        return {"site": int(self.sites[index]), "cut": float(self.cuts[index])}

    def informative(self, flat):
        """Maximize expected reduction of squared motion error.

        If m is the prior mean, then each split has gain
        ||sum_i w_i p_i (x_i - m)||^2 / (p(1-p)). The maximum over cuts
        occurs at a knot by concavity of optimal conditional loss.
        """
        y = np.asarray(flat, float)
        if (
            y.ndim != 2
            or len(y) != len(self.weights)
            or not np.isfinite(y).all()
            or not y.shape[1]
        ):
            raise ValueError("Need finite motion features in every world")
        z = y - self.weights @ y
        gram = (z @ z.T) / y.shape[1]
        variance = (self.high @ gram * self.high).sum(1)
        denom = self.mass * (1 - self.mass)
        gain = np.divide(
            variance, denom, out=np.zeros_like(denom), where=denom > 1.0e-12
        )
        return int(gain.round(10).argmax())

    def policies(self, costs, shared, tasks_per_group=None):
        """Minimum risk for each target. Return both branch actions before measuring."""
        c = np.ascontiguousarray(costs, dtype=float)
        if (
            c.ndim != 3
            or c.shape[-1] != len(self.weights)
            or not c.shape[0]
            or not c.shape[1]
            or not np.isfinite(c).all()
            or c.min() < 0
            or c.max() > 1e8
        ):
            raise ValueError("Expected loss by task, action and scenario")
        mean = c @ self.weights
        hi = (c.reshape(-1, c.shape[-1]) @ self.high.T).reshape(*mean.shape, -1)
        lo = mean[:, :, None] - hi
        expected = hi.min(1) + lo.min(1)
        best = expected.round(10).argmin(1)
        count = len(c) if tasks_per_group is None else tasks_per_group
        if type(count) is not int or count < 1 or len(c) % count:
            raise ValueError("Supply equally sized groups of targets")
        blind = expected.reshape(-1, count, len(self.cuts)).mean(1).round(10).argmin(1)
        outputs = []
        for i, row in enumerate(c):
            base = int(mean[i].round(10).argmin())
            policy = {
                "none": {
                    "site": -1,
                    "cut": 0.0,
                    "no": base,
                    "yes": base,
                    "estimated": float(mean[i, base]),
                }
            }
            for tag, j in (
                ("task", best[i]),
                ("motion", shared),
                ("blind", blind[i // count]),
            ):
                post = self.posterior(j)
                below, above = (post @ row.T).round(10).argmin(1)
                policy[tag] = {
                    **self.question(j),
                    "no": int(below),
                    "yes": int(above),
                    "estimated": float(
                        self.high[j] @ row[above]
                        + (self.weights - self.high[j]) @ row[below]
                    ),
                    "yes_mass": float(self.mass[j]),
                }
            outputs.append(policy)
        return outputs
