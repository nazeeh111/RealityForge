"""Post hoc sensitivity to one missing edge in the double-fork release.

The locked study must remain unchanged. No test response, interpolated
shape or guessed connectivity is added to the original comparison.
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.branches.data import ROSTER, manifest, masked
from experiments.branches.evaluate import BASE, MEASURE, SENSE, metric
from experiments.branches.fit import PRIMARY
from experiments.branches.models import Features
from experiments.branches.run import head, seal, verify_fit, verify_lock
from experiments.branches.topology import measured, paths
from forge.observer import advice, report, write
from forge.repair import insertions
from forge.sources import DEFAULT, ROOT
from forge.world import edges
from scripts.replication import raw


def deleted(t):
    """Collapse two adjacent spans, then ask where the missing marker fits."""
    pairs = edges(t.chains)
    degree = np.bincount(pairs.ravel())
    for i in np.where(degree == 2)[0].tolist():
        active = (pairs == i).any(1)
        a, b = pairs[active][pairs[active] != i].tolist()
        case = np.vstack((pairs[~active], [a, b]))
        result = insertions(t.start, case)
        best = result["alternatives"][0]
        yield int(sorted(best["span"]) == sorted([a, b])), result["ranking_radius_mm"]


def recovery(a, record, work):
    # This record has been opened for the investigation of its failed
    # schema. Rank and forecast with only prefix, anchors and designated site.
    with np.load(io.BytesIO(record), allow_pickle=False) as z:
        e = z["edge_connection"]
        y = z["full"][:, :, [0, 2, 1]] * [0.001, 0.001, -0.001]
    q = insertions(y[:2], e)
    cases = []
    for result in q["alternatives"][:2]:
        chains = paths(result["edges"], y.shape[1])
        t = measured(chains, y)
        f = Features.build(t)
        state, p = a.open_loop(f)
        c = f.chart
        details = advice(c, a)
        signal = y[:-1, details["point"]]
        z = a.observe(f, state, details["slot"], signal, False)
        cases.append((t, c, result, p[PRIMARY], z[PRIMARY], details))
    outcomes = []
    for i, (t, c, result, x, z, details) in enumerate(cases):
        doc = report(
            t,
            y,
            (x, z, details),
            "Assumed span · " + str(i + 1),
            {"kind": "markerless", "label": "Repaired topology · exploratory"},
        )
        doc["source"]["note"] = (
            "One attachment was guessed from two starting poses. "
            + doc["source"]["note"]
        )
        write(work / f"hypothesis-{i + 1}.json", doc)
        outcomes.append(
            {
                "span": result["span"],
                "offset_mm": result["offset_mm"],
                "open": metric(c, y, x),
                "sensor": metric(c, y, z),
            }
        )
    return {
        "point": q["point"],
        "ranking_radius_mm": q["ranking_radius_mm"],
        "candidates": outcomes,
    }


def summarize(case):
    with (ROOT / "results/branches/sequences.csv").open() as f:
        source = list(csv.DictReader(f))
    trial = {}
    for name, method in [("open", BASE), ("sensor", SENSE)]:
        rows = [r for r in source if r["method"] == method and r["stratum"] == "2sec"]
        if len(rows) != 90 or sum(bool(r.get("failure")) for r in rows) != 1:
            raise ValueError("Unexpected missing row count")
        modes = {}
        for i, mode in enumerate(["valid_only", "nearest", "runner_up"]):
            local = {}
            for group in ("branched_rope", "branched_wire"):
                vals = [r for r in rows if r["group"] == group and not r.get("failure")]
                if i and group == "branched_rope":
                    vals.append(case["candidates"][i - 1][name])
                local[group] = {
                    k: float(np.mean([float(row[k]) for row in vals])) for k in MEASURE
                }
            modes[mode] = {
                "groups": local,
                "mean": {
                    k: float(np.mean([g[k] for g in local.values()])) for k in MEASURE
                },
            }
        trial[name] = modes
    return trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT / "branches")
    p.add_argument("--source", type=Path, default=DEFAULT / "track-source")
    p.add_argument("--out", type=Path, default=DEFAULT / "branch-repair")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new directory")
    verify_lock(args.run)
    frozen = read(ROOT / "results/branches/integrity.json")
    for mode in ("open", "sensor"):
        # Reruns on other machines have new receipts and timings. Require
        # self-consistency under the original executable lock.
        sealed = seal(args.run, mode)
        if sealed["receipts"].keys() != frozen["seals"][mode]["receipts"].keys():
            raise ValueError("Different clip set")
    targets = manifest(args.run)["targets"]
    (failed,) = [r for r in targets if r.get("failure")]
    entry = next(x for x in read(ROSTER) if x["key"] == failed["key"])
    if entry["key"] != "branched_rope-2sec-006-002":
        raise ValueError("Unexpected failed import")
    g = entry["group"]
    a = head(args.run, g, verify_fit(args.run)[g]["file"])
    args.out.mkdir(parents=True)
    result = recovery(a, raw(args.source, entry), args.out)
    print("Hypotheses", result, flush=True)
    audit = {}
    for g in ("branched_rope", "branched_wire"):
        pairs = [
            val
            for r in targets
            if r["group"] == g and not r.get("failure")
            for val in deleted(masked(args.run, r))
        ]
        audit[g] = {
            "count": len(pairs),
            "correct": sum(i for i, _ in pairs),
            "stable_2mm": sum(s > 2 for _, s in pairs),
            "incorrect_stable_2mm": sum(i == 0 and s > 2 for i, s in pairs),
            "median_radius_mm": float(np.median([s for i, s in pairs])),
        }
    out = {
        "post_hoc": True,
        "original": digest(ROOT / "results/branches/decision.json"),
        "trial": entry["key"],
        "repair": result,
        "diagnostic": summarize(result),
        "leave_one_out": audit,
    }
    dump(args.out / "recovery.json", out)
    print(audit)


if __name__ == "__main__":
    main()
