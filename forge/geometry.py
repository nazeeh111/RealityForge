"""Infer metric constraints and compile competing structures.

The measured points are landmarks, not an observed surface. Every extra
brace or rest vector is an explicit, removable hypothesis.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

from .world import edges, axes, Model, check_tree


@dataclass(frozen=True)
class Law:
    stretch: float = 3e6
    bend: float = 1400.0
    drag: float = 3.0
    branch: float = 1.0
    end: float = 1.0
    junction: float = 2500.0
    scale: float = 1.0
    geometry: str = "median"
    contact: str = "elastic"
    material: str = "straight"
    memory: float = 0.0
    joint: str = "fan"
    penalty: float = 0.012

    def to_dict(self):
        return asdict(self)


@dataclass
class Geometry:
    chains: list
    rest: np.ndarray
    high: np.ndarray
    mass: np.ndarray
    triples: list
    mean_curve: np.ndarray
    braces: list

    def to_dict(self):
        return dict(
            chains=self.chains,
            rest=self.rest.tolist(),
            high=self.high.tolist(),
            mass=self.mass.tolist(),
            triples=self.triples,
            mean_curve=self.mean_curve.tolist(),
            braces=self.braces,
        )


def reconstruct(chains, frame, recordings):
    """Use only calibration data. For a single-pose fit, pass [initial]."""
    x = np.concatenate(recordings)
    check_tree(chains, x.shape[1])
    if x.ndim != 3 or x.shape[2] != 3 or not np.isfinite(x).all():
        raise ValueError("Calibration observations are incomplete")
    pairs = edges(chains)
    l = np.linalg.norm(x[:, pairs[:, 1]] - x[:, pairs[:, 0]], axis=2)
    med, high = np.quantile(l, [0.5, 0.9], axis=0)
    if np.any(med < 0.001) or np.any(med > 3):
        raise ValueError("Edges outside 1 mm–3 m. Check units and correspondence.")
    high = np.minimum(high, 1.08 * med)
    mass = np.bincount(pairs.ravel(), weights=np.repeat(med, 2))
    mass = np.clip(mass / mass.mean(), 0.3, 2.5)
    adj = {}
    triples, curves, braces = [], [], []
    basis = axes(x, frame)
    length = {tuple(pair): value for pair, value in zip(pairs, med)}
    for k, path in enumerate(chains):
        if k:
            # Tie the first edge to the incident rod using distance chords.
            root, child = path[:2]
            for node in adj[root]:
                chord = np.linalg.norm(x[:, node] - x[:, child], axis=1)
                braces.append([node, child, float(np.median(chord))])
        for a, b in zip(path, path[1:]):
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        for a, b, c in zip(path, path[1:], path[2:]):
            l0, l1 = length[a, b], length[b, c]
            u = float(l0 / (l0 + l1))
            size = float((l0 + l1) * 0.5)
            triples.append([a, b, c, u, size, k])
            r = x[:, b] - (1 - u) * x[:, a] - u * x[:, c]
            curves.append(np.median(np.einsum("ti,tij->tj", r, basis), axis=0))
    return Geometry(chains, med, high, mass, triples, np.array(curves), braces)


def compile_model(geometry, law, trial, substeps=1, sweeps=10, rest=None):
    """Materialize a hypothesis using only the initial pose and grip labels."""
    if trial.chains != geometry.chains:
        raise ValueError("The attachment tree changed. Reconstruct it first.")
    pairs = edges(trial.chains)
    pose = trial.start[1]
    basis = axes(pose, trial.material_frame)
    fixed = set(trial.fixed)
    if law.geometry == "pose":
        lengths = np.linalg.norm(pose[pairs[:, 1]] - pose[pairs[:, 0]], axis=1)
    elif law.geometry in ("arc", "refined"):
        lengths = geometry.high
    elif law.geometry == "median":
        lengths = geometry.rest
    else:
        raise ValueError("Unknown geometry")
    links = [
        [int(a), int(b), float(l * law.scale), law.stretch, int(law.material == "cord")]
        for (a, b), l in zip(pairs, lengths)
    ]
    if law.joint != "hinge":
        for a, b, distance in geometry.braces:
            if law.joint == "lock":
                distance = float(np.linalg.norm(pose[a] - pose[b]))
            elif law.joint != "fan":
                raise ValueError("Unknown junction")
            links.append([a, b, distance * law.scale, law.junction, 2])
    curves = []
    for i, (a, b, c, u, size, branch) in enumerate(geometry.triples):
        # A single-point grasp can transmit or release a bending moment.
        on_grip = b in fixed
        if on_grip and law.contact == "pivot":
            continue
        scale = min(8.0, (0.085 / size) ** 3)
        rate = law.bend * scale * (law.branch if branch else 1.0)
        if on_grip:
            rate *= law.end
        r = np.zeros(3)
        initial = (pose[b] - pose[a] * (1 - u) - pose[c] * u) @ basis
        if law.material == "inverse":
            if rest is None:
                raise ValueError("Missing inferred rest vectors")
            r = law.memory * rest[i]
        elif law.material == "history":
            r = law.memory * geometry.mean_curve[i]
        elif law.material == "set":
            r = law.memory * initial
        elif law.material not in ("straight", "cord"):
            raise ValueError("Unknown bending law")
        if on_grip and law.contact == "socket":
            r = initial
        curves.append([a, b, c, u, rate, *r])
    if law.geometry == "refined":
        return refine(geometry, trial, law, links, curves, substeps, sweeps)
    return Model(
        geometry.mass,
        np.asarray(links),
        np.asarray(curves).reshape(-1, 8),
        (substeps, sweeps, law.drag, 9.81, -1000.0, 0.4, 0.004, 0.0, 0.0, 0.0, 0.0, 0),
    )


def refine(g, trial, law, links, curves, substeps, sweeps):
    """Add hidden nodes on high-curvature spans. Preserve point identities.

    Each new node takes a share of the neighboring masses. A local cubic
    estimate is limited to a 12% lateral offset. The rest arc is an inferred
    upper-quantile chord. The curvature proxy scales as the product of its
    two arm lengths in the small-angle limit.
    """
    scores = {}
    neighbors = {}
    for branch_id, chain in enumerate(trial.chains):
        for j, (a, b) in enumerate(zip(chain, chain[1:])):
            left = chain[j - 1] if j else None
            right = chain[j + 2] if j + 2 < len(chain) else None
            neighbors[a, b] = left, right, branch_id
    for t, r in zip(g.triples, g.mean_curve):
        a, b, c, u, size, _ = t
        score = np.linalg.norm(r) / size
        for pair in [(a, b), (b, c)]:
            scores[pair] = max(scores.get(pair, 0.0), score)
    fixed = set(trial.fixed)
    eligible = [
        (a, b)
        for a, b, l, _, _ in links[: len(g.rest)]
        if l > 0.045 and (a not in fixed or b not in fixed)
    ]
    order = sorted(eligible, key=lambda p: -scores.get(p, 0))
    select = set(order[: max(0, min(96 - len(g.mass), 1 + len(g.mass) // 5))])
    mass = g.mass.tolist()
    updated, new_bends, extra, ids, length = [], [], [], {}, {}
    pose = trial.start
    basis = axes(pose[1], trial.material_frame)
    # Do not transfer a socket preload to a generated material point.
    curve_field = {b: np.array(r) for a, b, c, u, k, *r in curves if b not in fixed}
    for idx, row in enumerate(links):
        a, b, l, k, tension = row
        if idx >= len(g.rest) or (a, b) not in select:
            updated.append(row)
            length[a, b] = l
            continue
        left, right, branch_id = neighbors[a, b]
        chord = pose[:, b] - pose[:, a]
        before = pose[:, a] - pose[:, left] if left is not None else chord
        after = pose[:, right] - pose[:, b] if right is not None else chord
        direction = chord / np.maximum(
            np.linalg.norm(chord, axis=1, keepdims=True), 1e-8
        )
        bias = (before - after) / 16.0
        bias -= direction * (direction * bias).sum(1, keepdims=True)
        bias *= np.minimum(
            1.0,
            0.12 * l / np.maximum(np.linalg.norm(bias, axis=1, keepdims=True), 1e-8),
        )
        extra.append((pose[:, a] + pose[:, b]) * 0.5 + bias)
        h = ids[a, b] = len(mass)
        take = min(0.25 * g.mass[a], 0.25 * g.mass[b], 0.2 * mass[a], 0.2 * mass[b])
        mass[a] -= take
        mass[b] -= take
        mass.append(2 * take)
        length[a, h] = length[h, b] = 0.5 * l
        updated.extend(
            [[a, h, 0.5 * l, 2 * k, tension], [h, b, 0.5 * l, 2 * k, tension]]
        )
        r = np.zeros(3)
        if law.material == "set":
            r = law.memory * (bias[1] @ basis)
        elif law.material in ("history", "inverse"):
            nearby = [curve_field[j] for j in (a, b) if j in curve_field]
            if nearby:
                r = 0.25 * np.mean(nearby, axis=0)
        rate = law.bend * min(8.0, (0.17 / l) ** 3) * (law.branch if branch_id else 1.0)
        new_bends.append([a, h, b, 0.5, rate, *r])
    full = (
        np.concatenate([pose[1], np.stack(extra)[:, 1]], axis=0) if extra else pose[1]
    )
    for a, b, c, u, k, *rest in curves:
        left = ids.get((a, b), a)
        right = ids.get((b, c), c)
        scale = (0.5 if a != left else 1.0) * (0.5 if c != right else 1.0)
        l0, l1 = length[left, b], length[b, right]
        rate = k * min(8.0, scale**-1.5)
        u_new = l0 / (l0 + l1)
        r = np.array(rest) * scale
        if (b in fixed and law.contact == "socket") or law.material == "set":
            q = full[b] - (1 - u_new) * full[left] - u_new * full[right]
            r = (q @ basis) * (
                1.0 if b in fixed and law.contact == "socket" else law.memory
            )
        new_bends.append([left, b, right, u_new, rate, *r])
    return Model(
        np.asarray(mass),
        np.asarray(updated),
        np.asarray(new_bends).reshape(-1, 8),
        (substeps, sweeps, law.drag, 9.81, -1000.0, 0.4, 0.004, 0.0, 0.0, 0.0, 0.0, 0),
        np.stack(extra, axis=1) if extra else None,
    )
