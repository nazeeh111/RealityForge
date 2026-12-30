"""Independent replay and decision audit for a private two-second placement.

Physical units are metres in exported programs. Targets, the projected
reading and the additive error bound are in millimetres. A decision audit
does not certify that any of the candidate models matches a real object.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import buckle, film_model, table
from .planar import Trial
from .sources import ROOT

FORMAT = "rf-table-decision/1"
GUARD_MM = 1e-8
OUTCOME = {
    "action",
    "scenario",
    "program",
    "worst_mm",
    "miss_mm",
    "regret_mm",
    "strain",
}


def valid(b, description):
    if not b:
        raise ValueError(description)


@lru_cache(maxsize=1)
def kernel():
    f = ctypes.CDLL(str(ROOT / "build/option.so")).rf_options
    a = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = [ctypes.c_int] * 5 + [a] * 6
    f.restype = ctypes.c_int
    return f


def settings(law):
    items = list(
        dict.fromkeys(
            [
                law,
                *[s for family in film_model.FAMILIES for s in film_model.menu(family)],
            ]
        )
    )
    return [(model, side) for model in items for side in (1, -1)]


def actions(reach):
    valid(1.0 <= reach <= 240.0, "Use a positive grip budget up to 240 mm")
    phi = np.arange(12) * np.pi / 6
    u = np.stack([np.cos(phi), np.sin(phi)], axis=-1) * reach
    return np.vstack(([0.0, 0.0], 0.5 * u, u))


def future(t, handle, moves):
    valid(handle in (0, 1) and type(handle) is int, "Select a grip")
    valid(moves.shape == (25, 2) and np.isfinite(moves).all(), "Wrong motion grid")
    v = np.arange(1, 9) / 8
    s = v * v * (3 - 2 * v)
    x = np.broadcast_to(
        np.r_[t.ends[-1, 0].ravel(), t.angle[-1, 0]], (len(moves), 8, 6)
    ).copy()
    x[:, :, handle * 2 : handle * 2 + 2] += moves[:, None] * s[None, :, None] * 0.001
    return x


def run(t, law, side, u):
    valid(
        t.start.shape == (2, 1, 16, 2) and u.shape == (25, 8, 6) and side in (-1, 1),
        "Unsupported option inputs",
    )
    d = np.column_stack((t.ends.reshape(len(t.ends), 4), t.angle[:, 0]))
    out = np.empty((len(u), 9, 16, 2))
    diag = np.empty((len(u), 2))
    code = kernel()(
        len(t.ends),
        len(u),
        law.iterations,
        buckle.DRAG.index(law.law),
        side,
        t.start,
        d,
        law.row(),
        np.ascontiguousarray(u),
        out,
        diag,
    )
    valid(
        not code and np.isfinite(out).all() and np.isfinite(diag).all(),
        f"Invalid branch ({code})",
    )
    return out, diag


def action_trial(t, u):
    ends = np.concatenate([t.ends, u[:, :4].reshape(-1, 1, 2, 2)])
    angle = np.concatenate([t.angle, u[:, None, 4:]])
    return Trial(t.start, ends, angle)


def validate(value, reference, tol=1.0e-5):
    x, y = np.asarray(value), np.asarray(reference)
    if (
        x.dtype.kind not in "iuf"
        or x.shape != y.shape
        or not np.allclose(x, y, atol=tol, rtol=0.0)
    ):
        raise ValueError(
            "Cached control, prediction or objective does not match its replay"
        )


def clusters(points, bound):
    """All maximal ambiguity sets on the line, using sorted closed intervals."""
    radius = bound + GUARD_MM
    order = np.argsort(points, kind="stable")
    start = 0
    for j, h in enumerate(order):
        while points[h] - radius > points[order[start]] + radius:
            start += 1
        if (
            j + 1 == len(order)
            or points[order[j + 1]] - radius > points[order[start]] + radius
        ):
            yield order[start : j + 1]


def attainable(cost, axis_values, radius):
    return max(cost[m].max(axis=0).min() for m in clusters(axis_values, radius))


def all_directions(points, cost, bound):
    """Independent lower bound, grouping overlaps by gap rows.

    Parameterize a direction by a unit normal to each pair, rotated
    through plus or minus arcsin(2r/d). Between critical angles all
    pairwise interval intersections remain constant. Maximal cliques
    in this interval graph are exactly the maximal compatible sets.
    """
    radius = bound + GUARD_MM
    worst = float(cost.max(axis=0).min())
    oracle = float(cost.min(axis=1).max())
    if worst <= oracle:
        return worst
    n = len(cost)
    left, right = np.triu_indices(n, 1)
    for p in points:
        p = p - p.mean(0)
        deltas = p[left] - p[right]
        size = np.linalg.norm(deltas, axis=1)
        use = size > 2 * radius
        mid = np.arctan2(deltas[use, 0], -deltas[use, 1])
        spread = np.arcsin(2 * radius / size[use])
        cuts = np.unique(
            np.r_[0.0, np.pi, (mid - spread) % np.pi, (mid + spread) % np.pi]
        )
        theta = (cuts[1:] + cuts[:-1]) * 0.5
        theta = theta[np.diff(cuts) > 1.0e-12]
        # Worlds at the same location are often duplicates under both
        # simulated signs. Reduce identical ambiguity sets before scoring.
        for chunk in np.array_split(theta, max(1, (len(theta) + 63) // 64)):
            if not len(chunk):
                continue
            z = np.stack((np.cos(chunk), np.sin(chunk)), axis=1) @ p.T
            lefts = z - radius
            groups = (lefts[:, :, None] >= lefts[:, None, :]) & (
                lefts[:, :, None] <= (z + radius)[:, None, :]
            )
            # Given a radius profile, could any action strictly improve
            # on the current best at *every* compatible subset?
            possible = (
                (groups.astype(float) @ (cost >= worst).astype(float) == 0)
                .any(axis=-1)
                .all(axis=-1)
            )
            for k in np.flatnonzero(possible):
                worst = min(worst, float(attainable(cost, z[k], bound)))
                if worst <= oracle:
                    return worst
    return worst


def compatible(z, value, bound):
    valid(type(value) in (float, int) and np.isfinite(value), "Invalid reading")
    radius = bound + GUARD_MM
    return np.flatnonzero(((z - radius) <= value) & (value <= (z + radius)))


def audit_loss(choice, target, active, expected, tolerance):
    a = choice["action"]
    witness = choice["witness"]
    valid(
        type(a) is int
        and 0 <= a < target.shape[1]
        and type(witness) is int
        and witness in active,
        "Invalid action or witness",
    )
    worst = target[active].max(0)
    for x in (choice["mm"], worst.min(), worst[a], target[witness, a]):
        validate(x, expected, tolerance)


def verify(packet, tolerance=1.0e-3):
    valid(
        packet.get("format") == FORMAT and packet["units"] == "mm",
        "Use a table decision export",
    )
    source = packet["source"]
    valid(
        source in ("none", "entered", "film", "example", "tracked", "synthetic")
        and (source == "none") == (packet["value"] is None),
        "Inconsistent reading source",
    )
    prefix = packet["prefix"]
    tick = packet["tick"]
    valid(
        type(tick) is int
        and 1 <= tick <= 2991
        and len(prefix["ends"]) == len(prefix["turns"]) == tick + 1,
        "Wrong clock",
    )
    # The generic simulator starts at three ticks. A choice may begin as soon
    # as the second pose is observed, so temporarily repeat the last command.
    input_doc = dict(
        prefix, **{k: prefix[k] + prefix[k][-1:] for k in ("ends", "turns")}
    )
    p, law = table.parse(input_doc)
    valid(p.start.shape == (2, 1, 16, 2), "Expected a single 16-point cable")
    n = packet["node"]
    valid(
        type(n) is int
        and 1 <= n <= 14
        and type(packet["lead"]) is int
        and 0 <= packet["lead"] < 4,
        "Unknown target",
    )
    goal = np.asarray(packet["goal"], float)
    valid(goal.shape == (2,) and (np.abs(goal) <= 90000).all(), "Invalid target")
    validate(packet["goal"], goal)
    bound = packet["bound"]
    valid(
        type(bound) in (int, float) and 0 <= bound <= 1000.0,
        "Invalid measurement bound",
    )
    moves = np.asarray(packet["moves"], float)
    validate(moves, actions(packet["reach"]), 1.0e-10)
    exp = settings(law)
    valid(len(exp) == len(packet["entries"]), "Incomplete response set")
    if tick == 1:
        # Only the inputs up to this tick are forwarded to the C++ call.
        p.ends = p.ends[:2].copy()
        p.angle = p.angle[:2].copy()
    else:
        p = replace(p, ends=p.ends[:-1], angle=p.angle[:-1])
    u = future(p, packet["handle"], moves)
    responses = []
    strain = []
    for (model, side), stored in zip(exp, packet["entries"], strict=True):
        valid(stored == {"law": model.__dict__, "side": side}, "Candidate set changed")
        x, s = run(p, model, side, u)
        responses.append(x)
        strain.append(s)
    x = np.asarray(responses)
    costs = np.linalg.norm(x[:, :, -1, n, :] * 1000 - goal, axis=2)
    regret = costs - costs.min(axis=1)[:, None]
    objective = packet["objective"]
    valid(objective in ("miss", "regret"), "Unsupported objective")
    target = costs if objective == "miss" else regret
    positions = 1000 * x[:, 0, 0].transpose(1, 0, 2)
    question = packet["question"]
    validate(question["bound"], bound, 0)
    best = float(target.max(0).min())
    active = np.arange(len(target))
    audit_loss(question["before"], target, active, best, tolerance)
    validate(question["oracle"], float(target.min(1).max()), tolerance)
    optimal = all_directions(positions[1:-1], target, bound)
    validate(question["after"], optimal, tolerance)
    validate(question["saving"], best - optimal, tolerance)
    q = question["selected"]
    if q is not None:
        valid(type(q["node"]) is int and 1 <= q["node"] <= 14, "Invalid query")
        obs = positions[q["node"]]
        valid(
            type(q["angle"]) in (int, float) and 0 <= q["angle"] <= np.pi,
            "Invalid angle",
        )
        axis = np.asarray(q["axis"])
        validate(axis, [np.cos(q["angle"]), np.sin(q["angle"])], 1e-9)
        origin = obs.mean(0)
        validate(q["origin"], origin, tolerance)
        valid(
            optimal <= best and question["after"] < question["before"]["mm"],
            "Unhelpful measurement",
        )
        # Check the cross-runtime projection, then preserve the exact exported
        # interval endpoints when assessing boundary readings and witnesses.
        validate(q["z"], (obs - origin) @ axis, tolerance)
        z = np.asarray(q["z"], float)
        validate(attainable(target, z, bound), optimal, tolerance)
        witness = q["witness"]
        if source == "example":
            validate(packet["value"], z[0], 0)
        group = compatible(z, witness["value"], bound)
        valid(
            len(group) > 0 and witness["eligible"] == group.tolist(),
            "Wrong worst reading group",
        )
        audit_loss(witness, target, group, optimal, tolerance)
        if packet["value"] is not None:
            active = compatible(z, packet["value"], bound)
    else:
        valid(
            packet["value"] is None and abs(best - optimal) <= tolerance,
            "Missing or extra query",
        )
    valid(
        packet["compatible"] == active.tolist(),
        "Reading support differs under this replay",
    )
    result = {
        "source": source,
        "states": len(target),
        "actions": len(moves),
        "before_mm": best,
        "after_mm": float(optimal),
        "compatible": len(active),
    }
    if not len(active):
        valid(
            packet["status"] == "mismatch" and OUTCOME.isdisjoint(packet),
            "No compatible model",
        )
        return result
    a = packet["action"]
    witness = packet["scenario"]
    valid(
        packet["status"] == "simulation"
        and type(a) is int
        and 0 <= a < len(moves)
        and type(witness) is int
        and witness in active,
        "Invalid plan",
    )
    loss = float(target[active].max(0).min())
    if packet["value"] is not None:
        valid(loss <= question["after"] + tolerance, "Bound violated")
    for v in [packet["worst_mm"], target[active, a].max(), target[witness, a]]:
        validate(v, loss, tolerance)
    validate(packet["miss_mm"], costs[active, a].max(), tolerance)
    validate(packet["regret_mm"], regret[active, a].max(), tolerance)
    validate(packet["strain"], np.asarray(strain)[active, a].max(), tolerance)
    edited, material, choice = buckle.parse(packet["program"])
    fixed = action_trial(p, u[a])
    for name in ("start", "ends", "angle"):
        validate(getattr(edited, name), getattr(fixed, name), 1.0e-10)
    valid(exp[witness] == (material, choice[0]), "Displayed model substituted")
    path = buckle.rollout(edited, material, choice)[0]
    validate(path[-9:, 0], x[witness, a], 1.0e-10)
    result.update(action=a, worst_mm=loss)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument(
        "--out", type=Path, help="Save the checked program for the illustrated scenario"
    )
    a = cli.parse_args()
    doc = json.loads(a.file.read_text())
    try:
        result = verify(doc)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        cli.error(f"Invalid decision: {exc}")
    if a.out:
        if not result["compatible"]:
            cli.error("No compatible response")
        with a.out.open("x") as f:
            f.write(table.encoded(doc["program"]))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
