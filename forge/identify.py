"""Fit constrained cable models, keeping distinct plausible explanations."""

from dataclasses import dataclass, replace
import math
import numpy as np
from .world import solve
from .geometry import reconstruct, compile_model, Law
from .inverse import Inverse


@dataclass
class Candidate:
    law: Law
    rest: np.ndarray | None
    fit_mm: float = math.inf
    validation_mm: float = math.inf

    def model(self, g, trial):
        return compile_model(g, self.law, trial, rest=self.rest)

    def predict(self, g, trial):
        return solve(self.model(g, trial), trial)[0]

    def structure(self):
        a = self.law
        return (a.geometry, a.contact, a.material, a.joint)

    def to_dict(self):
        return dict(
            law=self.law.to_dict(),
            rest=None if self.rest is None else self.rest.tolist(),
            fit_mm=self.fit_mm,
            validation_mm=self.validation_mm,
        )


@dataclass
class Calibration:
    geometry: object
    inverse: Inverse
    trials: list
    y: list
    fit_count: int

    @classmethod
    def prepare(cls, trials, y):
        if len(y) < 3 or len(trials) != len(y):
            raise ValueError("Use at least three distinct calibration experiments")
        n = len(y) - max(1, len(y) // 4)
        g = reconstruct(trials[0].chains, trials[0].material_frame, y[:n])
        inverse = Inverse.fit(g, trials[:n], y[:n])
        return cls(g, inverse, trials, y, n)

    def candidate(self, law):
        rest = None
        if law.material == "inverse":
            rest = self.inverse.rest(self.geometry, law, law.penalty)
        return Candidate(law, rest)


def error_mm(pred, target, free):
    return (
        float(np.mean(np.linalg.norm(pred[2:, free] - target[2:, free], axis=-1))) * 1e3
    )


def plan(budget, family, seed, transfer=()):
    """Nested designs with the same number of candidate slots per family."""
    rng = np.random.default_rng(seed)
    # Every continuous parameter gets a stratified draw.
    v = np.array(
        [(rng.permutation(budget) + rng.random(budget)) / budget for _ in range(10)]
    ).T
    choices = rng.random((budget, 4))
    laws = []
    for i, u in enumerate(v):
        g, c, r, m = choices[i]
        law = Law(
            stretch=10 ** (5.3 + 2.4 * u[0]),
            bend=10 ** (2.55 + 2.1 * u[1]),
            drag=0.25 + 5.5 * u[2],
            branch=10 ** (u[3] * 2 - 1),
            end=10 ** (u[4] * 2 - 1),
            junction=10 ** (3 + 2.6 * u[5]),
            scale=0.99 + 0.02 * u[6],
            memory=0.12 + 0.84 * u[7],
            penalty=10 ** (-2.5 + 2 * u[8]),
        )
        if i < len(transfer):
            law = transfer[i]
        elif i < len(transfer) + 4:
            # Neutral reference points at several bending rates.
            law = Law(
                bend=(900.0, 3500.0, 9000.0, 22000.0)[i - len(transfer)],
                drag=1.8,
                junction=16000.0,
                memory=0.6,
                penalty=0.06,
            )
        else:
            law = replace(
                law,
                geometry="refined"
                if g < 0.20
                else "arc"
                if g < 0.40
                else "pose"
                if g < 0.55
                else "median",
                contact="pivot" if c < 0.2 else "socket" if c < 0.6 else "elastic",
                joint="hinge" if r < 0.2 else "lock" if r < 0.55 else "fan",
                material="cord"
                if m < 0.12
                else "straight"
                if m < 0.26
                else "inverse"
                if m < 0.42
                else "history"
                if m < 0.66
                else "set",
            )
        if family in ("fixed", "preload", "no_geometry"):
            law = replace(law, geometry="median", joint="fan")
        if family in ("fixed", "preload", "no_contact"):
            law = replace(law, contact="elastic")
        if family in ("fixed", "no_material"):
            law = replace(law, material="straight")
        if family == "preload":
            law = replace(law, material="inverse")
        if family == "no_inverse" and law.material == "inverse":
            law = replace(law, material="history")
        laws.append(law)
    return laws


def fit(cal, family="revision", budget=48, seed=724, transfer=()):
    """Screen on two fit interactions and promote on whole clips."""
    if budget < 8:
        raise ValueError("At least eight calibration slots are required")
    proposals = plan(budget, family, seed, transfer)
    models = [cal.candidate(law) for law in proposals]

    def loss(member, selection):
        try:
            return float(
                np.mean(
                    [
                        error_mm(member.predict(cal.geometry, t), x, t.free)
                        for t, x in zip(cal.trials[selection], cal.y[selection])
                    ]
                )
            )
        except (ValueError, FloatingPointError):
            return float("inf")

    for m in models:
        m.fit_mm = loss(m, slice(0, 2))
    shortlist = sorted(models, key=lambda m: m.fit_mm)[: min(12, budget)]
    for m in shortlist:
        if cal.fit_count > 2:
            m.fit_mm = (
                2 * m.fit_mm + (cal.fit_count - 2) * loss(m, slice(2, cal.fit_count))
            ) / cal.fit_count
        m.validation_mm = loss(m, slice(cal.fit_count, None))
    # No test observations ever participate in ranking.
    shortlist = [m for m in shortlist if np.isfinite(m.fit_mm + m.validation_mm)]
    if not shortlist:
        raise ValueError("All candidate rollouts failed")
    return sorted(shortlist, key=cost)


def cost(m):
    return 0.5 * (m.fit_mm + m.validation_mm)


def alternatives(ranked, limit=5, branched=True):
    """Prioritize different structures within the near-optimal set."""
    threshold = cost(ranked[0]) * 1.15 + 1
    near = [m for m in ranked if cost(m) <= threshold]
    unique, tail = [], []
    seen = set()
    for m in near:
        key = m.structure() if branched else m.structure()[:-1]
        (tail if key in seen else unique).append(m)
        seen.add(key)
    return (unique + tail)[:limit]


def weights(members):
    """Tempered empirical weights, not probabilities of physical truth."""
    losses = np.array([cost(m) for m in members])
    w = np.exp((losses.min() - losses) / max(0.1 * losses.min(), 1.0))
    return w / w.sum()


def ensemble(g, members, trial):
    x = np.stack([m.predict(g, trial) for m in members])
    return np.einsum("b,btij->tij", weights(members), x), x
