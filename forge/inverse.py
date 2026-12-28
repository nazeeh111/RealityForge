"""Estimate bending preloads after eliminating unknown axial reactions.

This is a linear identification step on complete *calibration* experiments.
No derivatives of a test trajectory are needed. The compensating rest vectors
are effective parameters, not measured stress-free shape or Young's modulus.
"""

from dataclasses import dataclass
import numpy as np

from .world import axes, edges


def stencil(geometry):
    b = np.zeros((len(geometry.triples), len(geometry.mass)))
    for i, (a, j, c, u, _, _) in enumerate(geometry.triples):
        b[i, [a, j, c]] = [u - 1, 1, -u]
    return b


def rates(g, law, fixed):
    return np.array(
        [
            law.bend
            * min(8.0, (0.085 / size) ** 3)
            * (law.branch if k else 1.0)
            * ((0 if law.contact == "pivot" else law.end) if b in fixed else 1.0)
            for a, b, c, u, size, k in g.triples
        ]
    )


def balance(x, free, pairs):
    """Return a projector that annihilates the span of edge tension forces."""
    t, n = x.shape[:2]
    keep = np.isin(pairs, free).any(axis=1)
    a, b = pairs[keep].T
    d = x[:, b] - x[:, a]
    d /= np.maximum(1e-8, np.linalg.norm(d, axis=-1, keepdims=True))
    unit = np.eye(n)
    direction = (unit[b] - unit[a])[:, free]
    j = np.einsum("en,tec->tenc", direction, d).reshape(t, len(a), -1)
    # Regularized projection also handles almost collinear rods.
    jt = j.transpose(0, 2, 1)
    return np.eye(3 * len(free)) - jt @ np.linalg.solve(
        j @ jt + 1e-6 * np.eye(len(a)), j
    )


@dataclass
class Inverse:
    gram: np.ndarray
    rhs: np.ndarray
    fixed: tuple

    @classmethod
    def fit(
        cls, geometry, trials, targets, *, stride=5, tension=True, brace_reactions=True
    ):
        fixed = trials[0].fixed
        frame = trials[0].material_frame
        free = trials[0].free
        b = stencil(geometry)
        pairs = edges(geometry.chains)
        if brace_reactions and geometry.braces:
            # Profile out the entire candidate reaction span. This is a
            # conservative loss of information for unbraced hypotheses.
            pairs = np.vstack((pairs, [[a, c] for a, c, _ in geometry.braces]))
        n_h = len(b)
        bf = b[:, free].T
        gram, rhs, nt = np.zeros((3 * n_h, 3 * n_h)), np.zeros((3 * n_h, n_h + 2)), 0
        for trial, y in zip(trials, targets):
            if (
                trial.fixed != fixed
                or trial.material_frame != frame
                or np.any(trial.driver[:, :, 0] != trial.driver[0, :, 0])
            ):
                raise ValueError("Calibrate each clamp layout separately")
            # Centered differences over 80ms at 100 Hz, within a single
            # calibration experiment. No derivatives cross a clip boundary.
            step = min(max(1, round(0.04 / trial.dt)), (len(y) - 1) // 2)
            i = np.arange(step, len(y) - step, stride)
            h = step * trial.dt
            x = y[i]
            v = (y[i + step] - y[i - step]) / (2 * h)
            a = (y[i + step] + y[i - step] - 2 * x) / (h * h)
            a[:, :, 2] += 9.81
            r = axes(x, frame)
            # Co-rotate the measured accelerations, including gravity. We
            # do not take derivatives of coordinates in this moving frame.
            force = np.stack([a @ r, v @ r], axis=-1)[:, free]
            force *= geometry.mass[None, free, None, None]
            curve = b @ x @ r
            columns = np.einsum("nh,thc->tnch", bf, curve)
            target = np.concatenate([force, columns], axis=-1).reshape(
                len(i), -1, n_h + 2
            )
            design = np.broadcast_to(
                np.kron(bf, np.eye(3)), (len(i), 3 * len(free), 3 * n_h)
            )
            if tension:
                p = balance(x @ r, free, pairs)
                design = p @ design
                target = p @ target
            design = design.reshape(-1, 3 * n_h)
            gram += design.T @ design
            rhs += design.T @ target.reshape(-1, n_h + 2)
            nt += len(i)
        if nt == 0:
            raise ValueError("Too few calibration frames")
        return cls(gram / nt, rhs / nt, tuple(fixed))

    def rest(self, g, law, penalty=0.012):
        k = rates(g, law, self.fixed)
        reg = np.where(k > 0, penalty, 1e9)
        a = self.gram + np.diag(np.repeat(reg, 3))
        force = np.linalg.solve(a, self.rhs @ np.r_[1.0, law.drag, k]).reshape(-1, 3)
        # Avoid inferring an enormous lever arm for a nearly free hinge.
        rest = force / np.maximum(1e-5, k[:, None])
        radius = np.array([t[4] for t in g.triples]) * 0.75
        norm = np.linalg.norm(rest, axis=1)
        return rest * np.minimum(1.0, radius / np.maximum(norm, 1e-10))[:, None]
