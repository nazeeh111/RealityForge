"""Evaluate complete free-node predictions under a rail-pose intervention."""

from __future__ import annotations

import numpy as np

from benchmarks.io import digest, read
from experiments.clearance.score import standards, write

from . import method as m
from . import rig, run

MAIN = "reflected_active"
OPEN = tuple(k + "_none" for k in m.MODES)
STATIC = tuple(
    k + "_" + p for k in ("minus", "plus", "collapsed") for p in m.OBSERVATIONS
)
COMPETITORS = tuple(
    k + "_" + p for k in m.MODES for p in ("active", "fixed") if k + "_" + p != MAIN
)
GROUPS = {
    "paired": rig.SIGNS,
    "original": ("minus",),
    "reversed": ("plus",),
    "absent": ("absent",),
}
TARGETS = {
    "sensing": (OPEN, "mm"),
    "placement": (STATIC, "mm"),
    "other_bit": (COMPETITORS, "mm"),
    "same_observation": (
        tuple(n + "_matched" for n in m.MODES if n != "reflected"),
        "mm",
    ),
    "vector": (("unturned_matched",), "mm"),
    "transfer": (("mechanical_active",), "mm"),
    "reflection": (("shape_only_active",), "mm"),
    "adjustment": (("shared_active",), "mm"),
    "choice": (("reflected_fixed",), "mm"),
    "weighting": (("uniform_active",), "mm"),
    "camera": (OPEN, "outside"),
    "camera_bit": (COMPETITORS, "outside"),
}


def evaluate(case, side, bundle, truth):
    d, pose, pred = bundle
    xyz, flag = truth
    err = pose - xyz[None, 3:, 2:, 2:12] * 1000
    events = flag[None, 3:, 2:]
    trigger = pred >= 0.5
    dist = np.linalg.norm(err, axis=-1)
    estimates = {
        "mm": dist.mean((2, 3)),
        "edge_mm": np.linalg.norm(np.diff(err, axis=3), axis=-1).mean((2, 3)),
        "change_mm": np.linalg.norm(err[:, :, 10:] - err[:, :, :-10], axis=-1).mean(
            (2, 3)
        ),
        "late_mm": dist[:, :, -40:].mean((2, 3)),
        "peak_mm": dist.max((2, 3)),
        "brier": np.square(pred - events).mean(-1),
        "hits": (trigger & events).sum(-1),
        "false": (trigger & ~events).sum(-1),
        "miss": (~trigger & events).sum(-1),
        "outside": (dist[:, :, 79:, [2, 4, 6]] > 8.0).mean((2, 3)),
    }
    for label, lo, hi in (
        ("none", 0, 0),
        ("fixed", 1, 2),
        ("active", 3, 4),
        ("matched", 5, 6),
    ):
        if label == "none":
            site, cut, prob = -1, 0.0, 0.0
        else:
            site = d[label]["site"]
            cut = d[label]["cut"]
            a, t, j = m.SITES[site]
            z = 1000 * (xyz[a, t, 6, j] - xyz[a, 1, 6, j])
            prob = float(np.clip(0.5 + (z - cut) / (2 * m.WIDTH), 0, 1))
        for i in range(6):
            vals = {
                k: float((1 - prob) * v[lo, i] + prob * v[hi, i])
                for k, v in estimates.items()
            }
            yield {
                "case": case,
                "side": side,
                "method": d["method"] + "_" + label,
                "move": i,
                "site": site,
                "cut_mm": cut,
                "yes": prob,
                **vals,
            }


def aggregate(rows):
    by = {}
    for r in rows:
        by.setdefault((r["case"], r["side"], r["method"]), []).append(r)
    out = []
    for k, t in sorted(by.items()):
        if sorted(v["move"] for v in t) != list(range(6)):
            raise ValueError("Incomplete motion")
        r = {a: t[0][a] for a in ("case", "side", "method", "site", "cut_mm", "yes")}
        for a in sorted(set(t[0]) - set(r) - {"move"}):
            r[a] = float(np.mean([v[a] for v in t]))
        out.append(r)
    return out


def verdict(keys, rows, quality, dev):
    sample = (
        None
        if dev
        else np.random.default_rng(149273).multinomial(24, np.full(24, 1 / 24), 20000)
        / 24
    )
    rows = {(r["case"], r["side"], r["method"]): r for r in rows}
    outcomes = {}
    for group, scene in GROUPS.items():
        ok = all(
            standards(z) for z in quality if z["phase"] != "test" or z["side"] in scene
        )

        def metric(name, key, s=scene):
            return np.array([np.mean([rows[k, h, name][key] for h in s]) for k in keys])

        tests = {}
        for rule, (refs, field) in TARGETS.items():
            names = sorted(refs)
            x = metric(MAIN, field)
            diffs = np.stack([metric(n, field) - x for n in names], axis=1)
            j = int(diffs.mean(0).argmin())
            other = names[j]
            gain = float(diffs[:, j].mean())
            reference = float(metric(other, field).mean())
            wins = int((diffs[:, j] > 1.0e-9).sum())
            ci = None
            counts = {}
            if sample is not None:
                g = sample @ diffs
                ci = np.quantile(g.min(1), [0.025, 0.975]).tolist()
                counts = {n: int((g.argmin(1) == i).sum()) for i, n in enumerate(names)}
            checks = {
                "all_valid": ok,
                "interval": ci is not None and ci[0] > 0.0,
                "wins": wins >= 16,
                "absolute": gain >= (1.0 if field == "mm" else 0.05),
                "relative": gain >= 0.1 * reference,
            }
            for key, bound in [("edge_mm", 0.25), ("change_mm", 0.25), ("brier", 0.02)]:
                checks[key] = (
                    float((metric(MAIN, key) - metric(other, key)).mean()) <= bound
                )
            tests[rule] = {
                "method": MAIN,
                "field": field,
                "mean": float(x.mean()),
                "rival": other,
                "reference": reference,
                "gain": gain,
                "wins": wins,
                "interval": ci,
                "rivals": counts,
                "conditions": checks,
                "pass": None if dev else all(checks.values()),
            }
        outcomes[group] = tests
    return outcomes


def score(root, ref, stamp, dev):
    start = rig.paired.clock()
    ids = run.inspect(root, dev, 2)
    input_signature = digest(root / "issued.json")
    recorded = digest(ref / "complete.json")
    if (root / "results").exists():
        raise ValueError("Protect earlier results")
    references = read(ref / "complete.json")
    expected = {k + "/" + side for k in ids for side in rig.HOLDOUT}
    if set(references) != expected:
        raise ValueError("Wrong support conditions")
    training = rig.history()
    nominal = read(rig.NOMINAL / "complete.json")
    shapes = list(rig.sim.specimens(*(rig.EXAMPLE if dev else run.TEST)))
    templates = read(root / "templates.json")
    costs = []
    quality = []
    signals = []

    def log(phase, case, side, values):
        costs.append({"phase": phase, "case": case, "side": side, **values})

    def record(phase, case, side, data):
        log(phase, case, side, data["cost"])
        quality.append({"phase": phase, "case": case, "side": side, **data["quality"]})

    log("prepare", "all", "all", read(root / "inputs.json")["cost"])
    log("library", "all", "all", read(root / "issued.json")["fit"])
    archive = m.library()
    for k in sorted(training):
        record("archive", k, "minus", rig.completed(rig.original(k), training[k]))
        record("nominal_old", k, "minus", rig.completed(rig.NOMINAL / k, nominal[k]))
    for k in ids:
        specimen = shapes[int(k)]
        t = rig.paired.trials(root, k)
        for proposed, expected_command in zip(
            t, rig.earlier.trials(specimen, rig.NEW), strict=True
        ):
            np.testing.assert_array_equal(proposed.start, expected_command.start)
            np.testing.assert_array_equal(proposed.driver, expected_command.driver)
        for side in rig.SIGNS:
            data = rig.completed(
                root / "template" / k / side, templates["outputs"][k][side]
            )
            if data["identity"]["specimen"] != rig.known_shape(
                t[0].start
            ).design() or data["identity"]["commands"] != [list(p) for p in rig.NEW]:
                raise ValueError("Wrong nominal inputs")
            record("nominal", k, side, data)
        issued = read(root / "issued" / (k + ".json"))
        log("prediction", k, "all", issued["cost"])
        bundle = list(m.predictions(t, root / "template" / k, archive))
        if [doc for doc, _, _ in bundle] != issued["plans"]:
            raise ValueError("Changed branch")
        for side in rig.HOLDOUT:
            name = k + "/" + side
            meta = rig.completed(ref / name, references[name])
            if meta["identity"] != {
                "owner": stamp,
                "specimen": specimen.design(),
                "side": side,
                "commands": [list(p) for p in rig.NEW],
            }:
                raise ValueError("Response mismatch")
            record("test", k, side, meta)
            x, y = m.extract(ref / name)
            np.testing.assert_allclose(
                x[:, :2], np.stack([p.start for p in t]), atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                x[:, :, :2],
                np.stack([p.driver[:, :2, 1:] for p in t]),
                atol=1e-9,
                rtol=0,
            )
            for b in bundle:
                signals.extend(evaluate(k, side, b, (x, y)))
        print("Reproduced both answers", k, flush=True)
    rows = aggregate(signals)
    gates = verdict(ids, rows, quality, dev)
    if (
        run.inspect(root, dev, 2) != ids
        or digest(root / "issued.json") != input_signature
        or digest(ref / "complete.json") != recorded
    ):
        raise ValueError("Different commitments")
    log("score", "all", "all", rig.paired.cost(start))
    receipt = {
        "dev": dev,
        "code": run.freeze(),
        "forecasts": input_signature,
        "outcomes": recorded,
        "archive": digest(rig.NOMINAL / "complete.json"),
        "cases": len(ids),
        "series": len(signals),
    }
    write(
        root / "results",
        {
            "motion.csv": rows,
            "timing.csv": costs,
            "quality.csv": quality,
            "verdict.json": gates,
            "receipt.json": receipt,
        },
    )
