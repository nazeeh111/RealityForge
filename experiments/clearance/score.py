"""All methods are fixed before scoring. Recompute both branches on replay."""

from __future__ import annotations

import csv

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.touch import method as motion

from . import method as m
from . import rig

PRIMARY = "corrected_protect"
NO_TEST = tuple(tag + "_" + s for tag in m.MODES for s in ("fixed", "prior", "mix"))
WITH_TEST = tuple(
    tag + "_" + s
    for tag in m.MODES
    for s in ("protect", "unrestricted", "uniform", "motion", "common", "priced")
    if tag + "_" + s != PRIMARY
)
POSITION = "corrected_bit"
CONTRASTS = {
    "decision": (PRIMARY, NO_TEST, "worst_mm"),
    "other_bits": (PRIMARY, WITH_TEST, "worst_mm"),
    "mean": (PRIMARY, NO_TEST, "mean_mm"),
    "randomize": ("corrected_option", NO_TEST, "worst_mm"),
    "coin": (PRIMARY, ("corrected_unrestricted",), "worst_mm"),
    "ignorance": (PRIMARY, ("corrected_uniform",), "worst_mm"),
    "motion": (POSITION, tuple(v + "_prior" for v in m.MODES), "position_mm"),
    "transfer": (
        POSITION,
        tuple(v + "_bit" for v in m.MODES if v != "corrected"),
        "position_mm",
    ),
    "fixed_support": (POSITION, tuple(v + "_bit" for v in rig.KNOWN), "position_mm"),
}


def true_costs(x, event):
    d = []
    c = event[3:, -20:].mean(-1)
    for i, y, z in m.TASKS:
        goal = x[0, 1, i] * 1000
        goal[1] += y
        goal[2] = z
        d.append(np.linalg.norm(x[3:, -20:, i] * 1000 - goal, axis=-1).mean(1))
    return np.array(d), c


def evaluate(q, z, c, d, f):
    # This expectation is evaluated on a single actual support. The worst
    # offset for this fixed pair and realized world is at an interval end.
    if "distribution" in q:
        a = np.array(q["distribution"])
        if a.shape != (6,) or not np.all(a >= 0) or abs(a.sum() - 1.0) > 1.0e-9:
            raise ValueError("Invalid mixture")
        v = a @ c - c.min()
        return v, v, a @ d, a @ f, 0.0
    index = q["site"]
    if not 0 <= index < len(z) or not 0 <= q["no"] < 6 or not 0 <= q["yes"] < 6:
        raise ValueError("Invalid rule")
    p = 0.5 + (z[index] - q["cut"]) / (2 * m.WIDTH)

    def val(a, bias=0):
        y = max(0, min(1, p + bias / (2 * m.WIDTH)))
        return a[q["no"]] * (1 - y) + a[q["yes"]] * y

    worst = max(val(c, m.BIAS), val(c, -m.BIAS))
    return worst - c.min() + m.PRICE, val(c) - c.min() + m.PRICE, val(d), val(f), 1.0


def movement(z, x, event, result):
    goal = x[3:, 2:, 2:12] * 1000
    err = result.poses - goal

    def average_norm(a):
        return np.linalg.norm(a, axis=-1).mean(axis=(1, 2, 3))

    deviation = result.contact - event[3:, 2:]
    truth = event[3:, 2:]
    flag = result.contact >= 0.5
    fields = {
        "position_mm": average_norm(err),
        "edge_mm": average_norm(np.diff(err, axis=3)),
        "change_mm": average_norm(err[:, :, 10:] - err[:, :, :-10]),
        "late_mm": average_norm(err[:, :, -40:]),
        "peak_mm": np.linalg.norm(err, axis=-1).max(axis=(2, 3)).mean(1),
        "brier": np.square(deviation).mean(axis=(1, 2)),
        "hits": (truth & flag).sum((1, 2)),
        "miss": (truth & ~flag).sum((1, 2)),
        "false": (~truth & flag).sum((1, 2)),
    }
    q = result.question
    p = float(np.clip(0.5 + (z[q["site"]] - q["cut"]) / (2 * m.WIDTH), 0, 1))
    for suffix, w in [("prior", [1.0, 0.0, 0.0]), ("bit", [0.0, 1 - p, p])]:
        yield result.tag + "_" + suffix, {n: float(w @ v) for n, v in fields.items()}


def rows(key, scene, xyz, force, methods):
    event = force > 0.005
    coords = motion.readings(xyz[None])[m.SITES, 0]
    d, f = true_costs(xyz, event)
    c = d + m.FEE * f
    check = motion.losses(motion.Menu(xyz[None], event[None]))[len(m.TASKS) :, :, 0]
    np.testing.assert_allclose(c, check, rtol=0, atol=1.0e-9)
    values = []
    predictions = []
    for r in methods:
        for kind in m.RULES:
            v = np.array(
                [
                    evaluate(q[kind], coords, c[i], d[i], f)
                    for i, q in enumerate(r.plans)
                ]
            )
            values.append((r.tag + "_" + kind, v))
        for name, data in movement(coords, xyz, event, r):
            predictions.append({"case": key, "surface": scene, "rule": name, **data})
    return values, predictions, c.min(1)


def compress(key, group, runs):
    rows = []
    for j, (rule, _) in enumerate(runs[0][0]):
        if any(r[0][j][0] != rule for r in runs):
            raise ValueError("Wrong method order")
        a = np.stack([r[0][j][1] for r in runs])
        b = np.stack([r[2] for r in runs])
        worst = a[:, :, 0].max(axis=0)
        expected = a[:, :, 1].mean(axis=0)
        price = a[:, :, 4].mean(axis=0) * m.PRICE
        record = {
            "case": key,
            "group": group,
            "rule": rule,
            "worst_mm": float(worst.mean()),
            "mean_mm": float(expected.mean()),
            "max_mm": float(worst.max()),
            "distance_mm": float(a[:, :, 2].mean()),
            "contact": float(a[:, :, 3].mean()),
            "probe": float(a[:, :, 4].mean()),
            "oracle_mm": float(b.mean()),
        }
        np.testing.assert_allclose(
            expected + b.mean(0),
            a[:, :, 2].mean(0) + m.FEE * a[:, :, 3].mean(0) + price,
            atol=1.0e-9,
            rtol=0,
        )
        rows.append(record)
    return rows


def standards(r):
    return (
        r["peak_N"] <= 5
        and r["tracking_mm"] <= 5
        and r["accel_m_s2"] <= 0.01
        and r["depth_mm"] <= 1
        and r["clearance_mm"] > 0
    )


def verdict(keys, decisions, motions, quality, dev):
    weights = None
    if not dev:
        weights = np.random.default_rng(78221).multinomial(
            len(keys), [1 / len(keys)] * len(keys), 20000
        ) / len(keys)
    results = {}
    for g, surfaces in (("known", rig.KNOWN), ("rail", (rig.STRESS,))):
        ok = all(
            standards(r)
            for r in quality
            if r["surface"] in surfaces or r["phase"] == "history"
        )
        d = {(r["case"], r["rule"]): r for r in decisions if r["group"] == g}
        trajectories = {(r["case"], r["rule"], r["surface"]): r for r in motions}

        def metric(name, field, given=d, data=trajectories, group=surfaces):
            if field in ("worst_mm", "mean_mm"):
                return np.array([given[k, name][field] for k in keys])
            return np.array(
                [np.mean([data[k, name, s][field] for s in group]) for k in keys]
            )

        checks = {}
        for key, (name, candidates, field) in CONTRASTS.items():
            target = metric(name, field)
            refs = sorted(candidates)
            gaps = np.column_stack([metric(h, field) - target for h in refs])
            j = int(np.argmin(gaps.mean(0)))
            delta = gaps[:, j]
            gain = float(delta.mean())
            ref = refs[j]
            fixed = float(metric(ref, field).mean())
            wins = int((delta > 1.0e-9).sum())
            band, selected = None, {}
            if weights is not None:
                r = weights @ gaps
                band = np.quantile(r.min(1), [0.025, 0.975]).tolist()
                counts = np.bincount(r.argmin(1), minlength=len(refs))
                selected = dict(zip(refs, counts.tolist(), strict=True))
            gates = {
                "absolute": gain >= 1,
                "relative": gain >= 0.1 * fixed,
                "wins": wins >= 16,
                "integrity": ok,
                "interval": band is not None and band[0] > 0.0,
            }
            if field == "position_mm":
                for a, cap in (("edge_mm", 0.25), ("change_mm", 0.25), ("brier", 0.02)):
                    gates[a] = float((metric(name, a) - metric(ref, a)).mean()) <= cap
            checks[key] = {
                "rule": name,
                "field": field,
                "reference": ref,
                "rival": fixed,
                "mean": float(target.mean()),
                "gain": gain,
                "wins": wins,
                "interval": band,
                "selections": selected,
                "checks": gates,
                "pass": None if dev else all(gates.values()),
            }
        results[g] = checks
    return results


def write(folder, items):
    folder.mkdir()
    for file, table in items.items():
        if file.endswith(".json"):
            dump(folder / file, table)
        else:
            with (folder / file).open("x", newline="") as f:
                writer = csv.DictWriter(f, list(table[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)


def verify_commands(submitted, spec):
    """Only the custodian sees the generation parameters."""
    for a, b in zip(submitted, rig.trials(spec, rig.NEW), strict=True):
        if not np.array_equal(a.start, b.start) or not np.array_equal(
            a.driver, b.driver
        ):
            raise ValueError("Different grip programs")


def oracle(key, actual):
    """Retrospective lower bound for all no-reading strategies per target.

    Give a planner every potential outcome for this specimen but conceal
    the actual support. Keep the game values for all 18 requests.
    """
    c = np.stack([a[0] for a in actual], axis=2)
    z = np.stack([a[1] for a in actual], axis=1)
    results = []
    for j, cost in enumerate(c):
        q = m.decide(np.eye(3), cost, z, width=m.WIDTH, bias=m.BIAS, price=m.PRICE)
        gap = cost - cost.min(0)
        results.append(
            {
                "case": key,
                "goal": j,
                "fixed_mm": q["fixed"],
                "lower_mm": q["lower"],
                "upper_mm": q["upper"],
                "binary_mm": q["best"],
                "with_skip_mm": min(q["upper"], q["best"] + m.PRICE),
                **{f"act{i}": v for i, v in enumerate(q["mix"])},
                **{f"prior{i}": v for i, v in enumerate(q["dual"])},
                **{f"loss{i}_{k}": float(gap[i, k]) for i, k in np.ndindex(gap.shape)},
            }
        )
    return results


def score(root, refs, keys, stamp, dev, seed):
    from .run import verify

    original = digest(root / "issued.json")
    catalog_before = digest(rig.ARCHIVE / "references.json")
    reference_before = digest(refs / "references.json")
    specs = list(rig.sim.specimens(*seed))
    issued = read(root / "issued.json")
    proof = read(refs / "references.json")
    catalog = read(rig.ARCHIVE / "references.json")
    surfaces = (*rig.KNOWN, rig.STRESS)
    if set(proof) != {k + "/" + s for k in keys for s in surfaces}:
        raise ValueError("Missing cases")
    lookup = {}
    quality = []
    costs = []

    def log(phase, item, k="all", surface="all"):
        costs.append({"phase": phase, "case": k, "surface": surface, **item})

    for phase, folder, records in [
        ("history", rig.ARCHIVE, catalog),
        ("test", refs, proof),
    ]:
        for label, signature in records.items():
            path = folder / label
            case, h = label.split("/")
            r = read(path / "receipt.json")
            if (
                digest(path / "receipt.json") != signature
                or digest(path / "motion.npz") != r["motion"]
                or r["surface"] != h
                or r["spec"]["idx"] != int(case)
                or r["old"] != (phase == "history")
                or r["stamp"] != (rig.identity() if phase == "history" else stamp)
            ):
                raise ValueError("Wrong simulated reference")
            if phase == "test":
                if r["spec"] != specs[int(case)].design():
                    raise ValueError("Wrong reference specimen")
                lookup[case, h] = path / "motion.npz"
            log(phase, r["cost"], case, h)
            quality.append({"phase": phase, "case": case, "surface": h, **r["quality"]})
    clock = rig.paired.clock()
    log("prepare", read(root / "inputs.json")["cost"])
    log("fit", issued["fit"])
    library = m.read_library()
    actions = []
    movement_scores = []
    oracles = []
    for k in keys:
        t = rig.paired.trials(root, k)
        verify_commands(t, specs[int(k)])
        data = list(m.predict(t, library))
        frozen = read(root / "forecast" / (k + ".json"))
        if [p.manifest() for p in data] != frozen["predictions"]:
            raise ValueError("Different precommitted action or prediction")
        log("forecast", frozen["cost"], k)
        group = []
        actual = []
        for h in surfaces:
            with np.load(lookup[k, h], allow_pickle=False) as f:
                y, force = f["xyz"], f["force"]
            np.testing.assert_allclose(
                y[:, :2], np.stack([a.start for a in t]), rtol=0, atol=1.0e-10
            )
            np.testing.assert_allclose(
                y[:, :, :2],
                np.stack([a.driver[:, :2, 1:] for a in t]),
                atol=1.0e-9,
                rtol=0,
            )
            if h in rig.KNOWN:
                d, f = true_costs(y, force > 0.005)
                z = motion.readings(y[None])[m.SITES, 0]
                actual.append((d + m.FEE * f[None, :], z))
            run = rows(k, h, y, force, data)
            movement_scores.extend(run[1])
            group.append(run)
        oracles.extend(oracle(k, actual))
        actions.extend(compress(k, "known", group[:3]))
        actions.extend(compress(k, "rail", group[3:]))
        print("Reissued and scored", k, flush=True)
    result = verdict(keys, actions, movement_scores, quality, dev)
    if (
        verify(root, dev) != keys
        or digest(root / "issued.json") != original
        or digest(refs / "references.json") != reference_before
        or digest(rig.ARCHIVE / "references.json") != catalog_before
    ):
        raise ValueError("Commitments changed during score")
    log("score", rig.paired.cost(clock))
    fields = {
        "development": dev,
        "sources": issued["sources"],
        "cases": len(keys),
        "commitments": digest(root / "issued.json"),
        "responses": digest(refs / "references.json"),
        "history": digest(rig.ARCHIVE / "references.json"),
    }
    write(
        root / "results",
        {
            "decisions.csv": actions,
            "oracle.csv": oracles,
            "motion.csv": movement_scores,
            "quality.csv": quality,
            "timing.csv": costs,
            "receipt.json": fields,
            "gates.json": result,
        },
    )
