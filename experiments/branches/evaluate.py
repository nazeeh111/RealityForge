"""Score only after both prediction channels have been sealed."""

from __future__ import annotations

from collections import Counter

import numpy as np

from benchmarks.io import digest, dump, read
from forge.world import edges
from scripts import markerless, replication

from .data import GROUPS, LOCK, NODES, ROSTER, fingerprints, manifest, masked, read_np
from .fit import FIXED, METHODS, PRIMARY
from .run import count_sites
from .topology import Chart, decode

MEASURE = (
    "mm",
    "distant_mm",
    "response_mm",
    "edge_mm",
    "early_mm",
    "late_mm",
    "trigger_mm",
    "timing_mm",
    "worst_mm",
)
BASE = "open_" + PRIMARY
SENSE = "sensor_" + PRIMARY
ARMS = (
    tuple("open_" + m for m in METHODS)
    + tuple("sensor_" + m for m in (*METHODS, "harmonic", "lag4", "placebo"))
    + ("uniform", "spread", "central")
)
ALL = ARMS + tuple(f"site_{i}" for i in range(5))


def names(group):
    return ARMS + tuple(f"site_{i}" for i in range(count_sites(group)))


def central(c):
    """A calibration-free site by mean tree distance, in edges."""
    n = len(c.raw.start[0])
    distance = np.full((n, n), n + 1, dtype=int)
    np.fill_diagonal(distance, 0)
    for i, j in edges(c.raw.chains):
        distance[i, j] = distance[j, i] = 1
    for k in range(n):
        distance = np.minimum(distance, distance[:, [k]] + distance[[k], :])
    return int(distance[c.observed_sites[:2]][:, c.scored].sum(1).argmin())


def metric(c, y, p):
    """Compare the same original degree-two markers under every choice."""
    t = c.raw
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Missing or invalid trajectory")
    np.testing.assert_allclose(p[:2], y[:2], rtol=0, atol=1.0e-10)
    np.testing.assert_allclose(p[:, t.fixed], y[:, t.fixed], rtol=0, atol=1.0e-10)
    delta = (p[2:] - y[2:]) * 1000
    d = delta[:, c.scored]
    mm = np.linalg.norm(d, axis=2)
    e = edges(t.chains)
    # Both ends of a scored directed edge must remain unobserved.
    incident = e[np.isin(e, c.observed_sites).any(1)].ravel()
    far = np.setdiff1d(c.scored, incident)
    if not len(far):
        raise ValueError("No target beyond the measurement neighborhood")
    keep = np.isin(e, c.scored).all(1)
    if not keep.any():
        raise ValueError("No unobserved internal spans")
    a, b = e[keep].T
    # A deterministic camera target at the trunk point nearest its middle
    # in initial arclength, with ties in the supplied trunk order.
    trunk = t.chains[0]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t.start[1, trunk], axis=0), axis=1))]
    index = min(
        (i for i in range(len(s)) if trunk[i] in c.scored),
        key=lambda j: abs(s[j] - s[-1] / 2),
    )
    i = trunk[index]
    target = y[1, i] + 0.1 * c.rot[1, :, 1] + np.array([0, 0, -0.04])
    # For the lagged observation arm use only a stopping rule online. The
    # oracle timing result is separately labelled as retrospective.
    x = np.linalg.norm(p[15:, i] - target, axis=1) * 1000
    z = np.linalg.norm(y[15:, i] - target, axis=1) * 1000
    hits = np.flatnonzero(x <= 70.0)
    return {
        "mm": float(mm.mean()),
        "distant_mm": float(np.linalg.norm(delta[:, far], axis=2).mean()),
        "worst_mm": float(mm.max()),
        "response_mm": float(np.linalg.norm(d[3:] - d[:-3], axis=2).mean()),
        "edge_mm": float(np.linalg.norm(delta[:, a] - delta[:, b], axis=2).mean()),
        "early_mm": float(mm[:30].mean()),
        "late_mm": float(mm[-30:].mean()),
        "timing_mm": float(z[x.argmin()] - z.min()),
        "trigger_mm": float(z[hits[0] if len(hits) else -1] - z.min()),
    }


def summarize(rows, roster):
    test = {r["key"]: r for r in roster if r["role"] == "test"}
    lookup = {(r["key"], r["method"]): r for r in rows}
    inventory = {(k, m) for k, r in test.items() for m in names(r["group"])}
    if len(rows) != len(inventory) or lookup.keys() != inventory:
        raise ValueError("Missing or duplicated comparisons")
    for r in rows:
        ref = test[r["key"]]
        if (
            any(r[k] != ref[k] for k in ("group", "stratum"))
            or int(r["chunk"]) != ref["chunk"]
        ):
            raise ValueError("Changed scoring block")
        if not np.isfinite([float(r[m]) for m in MEASURE]).all():
            raise ValueError("Missing metric")

    def mean(ids, m, col="mm"):
        return float(np.mean([float(lookup[k, m][col]) for k in ids]))

    sections = {}
    for k, r in test.items():
        sections.setdefault((r["group"], r["stratum"]), []).append(k)
    means = []
    for (group, stratum), ids in sorted(sections.items()):
        for m in names(group):
            means.append(
                {
                    "group": group,
                    "stratum": stratum,
                    "method": m,
                    "n": len(ids),
                    "failures": sum(bool(lookup[k, m].get("failure")) for k in ids),
                    **{metric: mean(ids, m, metric) for metric in MEASURE},
                }
            )
    panels = [sections[g, "2sec"] for g in GROUPS]

    def avg(m, col="mm"):
        return 0.5 * sum(mean(ids, m, col) for ids in panels)

    failed = sum(bool(r.get("failure")) for r in rows)
    overall = [{"method": m, **{k: avg(m, k) for k in MEASURE}} for m in ARMS]
    overall.sort(key=lambda r: r["mm"])

    def compare(candidate, rival):
        gains = [mean(ids, rival) - mean(ids, candidate) for ids in panels]
        groups = {}
        for ids in panels:
            for i in ids:
                key = (test[i]["group"], test[i]["chunk"])
                groups.setdefault(key, []).append(i)
        effects = {
            f"{k[0]}-{k[1]}": mean(ids, rival) - mean(ids, candidate)
            for k, ids in groups.items()
        }
        wins = sum(g > 0.0 for g in effects.values())
        return {
            "candidate": candidate,
            "reference": rival,
            "reference_mm": avg(rival),
            "candidate_mm": avg(candidate),
            "gain_mm": avg(rival) - avg(candidate),
            "group_gains_mm": gains,
            "wins": wins,
            "chunks": effects,
            "more_than_half": wins > len(groups) / 2,
            "trigger_change_mm": avg(candidate, "trigger_mm")
            - avg(rival, "trigger_mm"),
        }

    fixed = min(("open_" + m for m in FIXED), key=avg)
    fixed_sensor = min(("sensor_" + m for m in FIXED), key=avg)

    def best_by_group(prefix, candidate):
        results = {}
        for group, ids in zip(GROUPS, panels):
            ref = min((prefix + m for m in FIXED), key=lambda m, ids=ids: mean(ids, m))
            results[group] = {
                "reference": ref,
                "mm": mean(ids, ref),
                "gain_mm": mean(ids, ref) - mean(ids, candidate),
            }
        return results

    local_fixed = best_by_group("open_", BASE)
    mech = compare(BASE, fixed)
    value = compare(SENSE, BASE)
    placement = compare(SENSE, "uniform")

    def passed(d):
        return (
            failed == 0
            and min(d["group_gains_mm"]) > 0
            and d["gain_mm"] >= max(2.0, 0.1 * d["reference_mm"])
            and d["more_than_half"]
            and d["trigger_change_mm"] <= 2.0
        )

    return (
        {
            "failures": failed,
            "open": mech,
            "measurement": value,
            "placement": placement,
            "same_sensor": compare(SENSE, fixed_sensor),
            "vs_spread": compare(SENSE, "spread"),
            "vs_central": compare(SENSE, "central"),
            "vs_placebo": compare(SENSE, "sensor_placebo"),
            "fixed_by_group": local_fixed,
            "same_sensor_by_group": best_by_group("sensor_", SENSE),
            "structure_passed": passed(mech)
            and all(x["gain_mm"] > 0 for x in local_fixed.values()),
            "measurement_passed": passed(value),
            "placement_passed": bool(
                failed == 0
                and placement["gain_mm"] >= 1.0
                and min(placement["group_gains_mm"]) > 0
                and placement["more_than_half"]
                and avg(SENSE) <= min(avg("spread"), avg("central"))
            ),
        },
        means,
        overall,
    )


def evaluate(run, source, report, integrity):
    inventory = read(ROSTER)
    meta = manifest(run, verify_signals=True)
    observed = read(run / "outcome/index.json")
    test = [i for i in inventory if i["role"] == "test"]
    calibration = {g: set() for g in GROUPS}
    for entry, item in zip(
        [i for i in inventory if i["role"] == "fit"], meta["calibration"], strict=True
    ):
        record = replication.raw(source, entry)
        g = entry["group"]
        t, y = decode(record, NODES[g])
        if t.chains != item["chains"]:
            raise ValueError("Calibration structure changed")
        np.testing.assert_array_equal(
            y,
            read_np(run / "calibration" / (entry["key"] + ".npz"), item["sha256"], "y"),
        )
        calibration[g].update(fingerprints(y))
    prior = {g: set() for g in GROUPS}
    heads = read(run / "fit.json")["heads"]
    rows = []
    for entry, row, ref in zip(test, meta["targets"], observed, strict=True):
        key, g = entry["key"], entry["group"]
        if not key == row["key"] == ref["key"]:
            raise ValueError("Outcome order changed")
        label = {k: entry[k] for k in ("key", "group", "stratum", "chunk")}
        scores = {}
        fail = row.get("failure")
        if not fail:
            u, y = decode(replication.raw(source, entry), NODES[g])
            np.testing.assert_array_equal(
                y, read_np(run / "outcome" / (key + ".npz"), ref["y"], "y")
            )
            t = masked(run, row)
            if t.to_dict() != u.to_dict() or len(y) != ref["frames"]:
                raise ValueError("Staged poses or paths differ")
            c = Chart.build(t)
            overlap = fingerprints(y)
            if overlap & calibration[g] or len(prior[g] & overlap) != ref["shared_15"]:
                raise ValueError("Raw overlap mismatch")
            prior[g].update(overlap)
            if c.observed_sites != ref["sites"]:
                raise ValueError("Changed site assignment")
            for j, i in enumerate(c.observed_sites):
                x = read_np(
                    run / "signal" / (key + f"-{j}.npz"), row["signals"][j], "history"
                )
                np.testing.assert_array_equal(x, y[:-1, i])
        for mode in ("open", "sensor"):
            info = read(run / mode / (key + ".json"))
            if "failure" in info:
                fail = info["failure"]
                continue
            with np.load(run / mode / (key + ".npz"), allow_pickle=False) as data:
                for m in data.files:
                    if m == "responses":
                        continue
                    name = m if m.startswith("site_") else mode + "_" + m
                    scores[name] = metric(c, y, data[m])
        if not fail:
            settings = heads[g]["stats"]
            if scores[f"site_{settings['slot']}"] != scores[SENSE]:
                raise ValueError("Site replay changed")
            scores["uniform"] = {
                m: float(np.mean([scores[f"site_{i}"][m] for i in range(len(c.sites))]))
                for m in MEASURE
            }
            scores["central"] = scores[f"site_{central(c)}"]
            scores["spread"] = scores[f"site_{settings['spread_slot']}"]
        for name in names(g):
            if name not in scores and not fail:
                raise ValueError("Missing method")
            value = scores.get(
                name, {**dict.fromkeys(MEASURE, 1000.0), "failure": fail}
            )
            rows.append({**label, "method": name, **value})
    d, means, overall = summarize(rows, inventory)
    report.mkdir(parents=True, exist_ok=True)
    markerless.table(report / "sequences.csv", rows)
    markerless.table(report / "conditions.csv", means)
    markerless.table(report / "primary.csv", overall)
    dump(report / "decision.json", d)
    dump(
        report / "integrity.json",
        {
            "lock": digest(LOCK),
            "fit": heads,
            "preparation": meta["elapsed"],
            "seals": integrity,
            "targets": observed,
            "counts": dict(Counter(r["role"] for r in inventory)),
        },
    )
    print({k: v for k, v in d.items() if type(v) in (int, bool)})
    print(overall[:3])
