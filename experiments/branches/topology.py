"""A material-coordinate chart between observations of the same tree.

Only topology and the second pose determine the operators. An interpolated
position on the model grid never becomes an observed landmark.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

from forge.world import Trial, axes, check_tree, edges

LEFT, RIGHT = 0, 12
FORKS = (4, 8)
HZ = 30.0


def paths(graph, n):
    """Use the released initializer's first two leaf segments as anchors.

    No motion magnitude or future observation helps assign grips. New
    captures instead supply the anchor-to-anchor trunk explicitly.
    """
    e = np.asarray(graph)
    if (
        e.shape != (n - 1, 2)
        or e.dtype.kind not in "ifu"
        or not np.isfinite(e).all()
        or not np.all(e == np.floor(e))
        or e.min() < 0
        or e.max() >= n
    ):
        raise ValueError("Expected a finite tree on the recorded IDs")
    adj = [set() for _ in range(n)]
    for i, j in e.astype(int).tolist():
        if i == j or i in adj[j]:
            raise ValueError("Duplicate or degenerate edge")
        adj[i].add(j)
        adj[j].add(i)
    junctions = [i for i, row in enumerate(adj) if len(row) > 2]
    leaves = [i for i in e.ravel().astype(int).tolist() if len(adj[i]) == 1]
    if len(junctions) != 2 or len(leaves) not in (4, 5):
        raise ValueError("Expected two forks with four or five leaves")

    def arm(leaf):
        result = [leaf]
        while result[-1] not in junctions:
            todo = adj[result[-1]].difference(result)
            if len(todo) != 1:
                raise ValueError("Inconsistent arm")
            result.append(todo.pop())
        return result

    arms = [arm(i) for i in leaves]
    first, second = arms[:2]
    if first[-1] == second[-1]:
        raise ValueError("First two leaf segments do not reach opposite forks")
    branch_ids = {j for path in arms for j in path[:-1]}
    trunk = first.copy()
    while trunk[-1] != second[-1]:
        step = adj[trunk[-1]] - branch_ids - set(trunk)
        if len(step) != 1:
            raise ValueError("Ambiguous connection between forks")
        trunk.append(step.pop())
    result = [trunk + second[-2::-1]] + [path[::-1] for path in arms[2:]]
    check_tree(result, n)
    return result


def decode(data, n):
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        p = np.asarray(f["full"], dtype=float)
        chains = paths(f["edge_connection"], n)
    if (
        p.ndim != 3
        or p.shape[1:] != (n, 3)
        or not 16 <= len(p) <= 150
        or not np.isfinite(p).all()
        or abs(p).max() > 10000
    ):
        raise ValueError("Invalid raw camera track")
    xyz = np.ascontiguousarray(p[:, :, [0, 2, 1]] * np.array([0.001, 0.001, -0.001]))
    return measured(chains, xyz), xyz


def measured(chains, xyz):
    return Trial.measured(chains, [chains[0][0], chains[0][-1]], xyz, 1 / HZ)


def distances(p):
    spans = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if np.min(spans) < 0.0001:
        raise ValueError("Indistinguishable starting markers")
    return np.r_[0.0, np.cumsum(spans)]


def linear(x, y):
    """Map values at increasing knots x to query coordinates y."""
    b = np.clip(np.searchsorted(x, y), 1, len(x) - 1)
    a = b - 1
    u = (y - x[a]) / (x[b] - x[a])
    z = np.zeros((len(y), len(x)))
    z[np.arange(len(y)), a] = 1.0 - u
    z[np.arange(len(y)), b] = u
    return z


@dataclass
class Chart:
    raw: Trial
    mesh: Trial
    encode: np.ndarray
    decode: np.ndarray
    observed_sites: list[int]
    sites: list[int]
    scored: list[int]
    span: np.ndarray
    affine: np.ndarray
    rot: np.ndarray

    @classmethod
    def build(cls, t):
        if abs(t.dt - 1 / HZ) > 1e-6:
            raise ValueError("Use 30 Hz")
        trunk, *arms = t.chains
        if (
            len(arms) not in (2, 3)
            or set(t.fixed) != {trunk[0], trunk[-1]}
            or not np.all(t.driver[:, :, 0] == t.driver[0, :, 0])
        ):
            raise ValueError("Expected two imposed ends of a double fork")
        roots = [b[0] for b in arms]
        if not set(roots).issubset(trunk[1:-1]) or len(set(roots)) != 2:
            raise ValueError("Need side arms at exactly two inner junctions")
        if roots.count(next(i for i in trunk if i in roots)) > 1:
            trunk = trunk[::-1]
        a, b = [i for i, x in enumerate(trunk) if x in roots]
        pose = t.start[1]
        # Orient by degree, then by supplied end order. Within a fork,
        # order side arms by decreasing apparent length at sample one.
        arms = sorted(arms, key=lambda x: (trunk.index(x[0]), -distances(pose[x])[-1]))
        pieces = [trunk[: a + 1], trunk[a : b + 1], trunk[b:]] + arms
        jids = [FORKS[0] if p[0] == trunk[a] else FORKS[1] for p in arms]
        mesh_arms = [
            [j] + list(range(13 + 4 * i, 17 + 4 * i)) for i, j in enumerate(jids)
        ]
        targets = [list(range(i, i + 5)) for i in (0, 4, 8)] + mesh_arms
        n = 13 + 4 * len(arms)
        enc = np.zeros((n, len(pose)))
        dec = np.zeros_like(enc.T)
        for path, target in zip(pieces, targets):
            s = distances(pose[path])
            grid = np.linspace(0, s[-1], 5)
            enc[np.ix_(target, path)] = linear(s, grid)
            dec[np.ix_(path, target)] = linear(grid, s)
        if not all(
            np.allclose(v.sum(1), 1.0) and v.min() >= -1.0e-12 for v in (enc, dec)
        ):
            raise ValueError("Invalid material chart")
        grips = [trunk[0], trunk[-1]]
        u = np.zeros((len(t.driver), n, 4))
        u[:, [LEFT, RIGHT]] = t.driver[:, grips]
        mesh = Trial(
            [list(range(13))] + mesh_arms, t.dt, enc @ t.start, u, (LEFT, RIGHT)
        )
        obs = [trunk[a], trunk[b]] + [p[-1] for p in arms]
        sites = [*FORKS] + [p[-1] for p in mesh_arms]
        core = sorted(set(t.free.tolist()) - set(obs))
        if not core or not np.array_equal(enc[sites], np.eye(len(pose))[obs]):
            raise ValueError("Sensor must correspond to one real observed point")
        pair = edges(t.chains)
        lengths = np.linalg.norm(pose[pair[:, 1]] - pose[pair[:, 0]], axis=1)
        rot = axes(t.driver[:, grips, 1:], (0, 1))
        left, right = t.driver[:, grips, 1:].transpose(1, 0, 2)
        r = distances(pose[trunk])
        q = np.zeros(len(pose))
        q[trunk] = r / r[-1]
        for arm in arms:
            q[arm] = q[arm[0]]
        chord = left[:, None] + (right - left)[:, None] * q[None, :, None]
        base = chord + ((pose - chord[1]) @ rot[1]) @ rot.transpose(0, 2, 1)
        base[:, grips] = t.driver[:, grips, 1:]
        base[:2] = t.start
        return cls(t, mesh, enc, dec, obs, sites, core, lengths, base, rot)

    def lift(self, x):
        """Pull back displacements, retaining the measured sub-grid geometry."""
        y = self.affine + self.decode @ (x - self.encode @ self.affine)
        y[:, self.raw.fixed] = self.raw.driver[:, self.raw.fixed, 1:]
        y[:2] = self.raw.start
        return y
