"""Audit the released tables and derive paired checks without touching forecasts."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, inputs, read
from benchmarks.metrics import decision, score
from benchmarks.predict import PRIMARY, RIVALS
from forge.sources import TEST


def data(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def solo(run):
    out = []
    for name in TEST:
        if name.startswith("D"):
            continue
        directory = run / "solo" / name
        probes = {item["id"]: t for item, t in inputs(run / "input" / name)[2]}
        for receipt in sorted(directory.glob("*.json")):
            rec = read(receipt)
            k = rec["id"]
            path = directory / (k + ".npz")
            if rec["sha256"] != digest(path):
                raise ValueError("Changed isolated replay")
            with np.load(path, allow_pickle=False) as f:
                isolated = f["deft"]
            with np.load(
                run / "reference" / name / (k + ".npz"), allow_pickle=False
            ) as f:
                batched = f["deft"]
            with np.load(
                run / "outcome" / name / (k + ".npz"), allow_pickle=False
            ) as f:
                truth = f["y"]
            t = probes[k]
            gap = 1000 * np.linalg.norm((isolated - batched)[2:, t.free], axis=-1)
            rec.update(
                mean_prediction_change_mm=float(gap.mean()),
                peak_prediction_change_mm=float(gap.max()),
                isolated_mm=score(t, isolated, truth)["mm"],
                batched_mm=score(t, batched, truth)["mm"],
            )
            out.append(rec)
    if len(out) != 6:
        raise ValueError("Need all six layout checks")
    return out


def analysis():
    root = Path("results/recorded")
    rows = data(root / "sequences.csv")
    samples = data(root / "objects.csv")
    methods = sorted({r["method"] for r in samples})
    names = sorted({r["object"] for r in samples})
    pairs = read("benchmarks/roster.json")
    expected = [
        (n, f"{i:03d}")
        for n in names
        for i, name in enumerate(pairs[n]["targets"])
        if "_mid_clamp/" not in name
    ]
    cleaned = [
        dict(r, mm=float(r["mm"]), trigger_mm=float(r["trigger_mm"])) for r in rows
    ]
    for r in cleaned:
        if not r.get("failure"):
            r.pop("failure", None)
    gate = decision(cleaned, TEST, PRIMARY, RIVALS, expected)
    stored = read(root / "decision.json")
    np.testing.assert_allclose(gate["ci"], stored["ci"], atol=1e-7)
    assert gate["passed"] == stored["passed"] and gate["best"] == stored["best"]

    def vector(method, metric="mm", grip="ends", only=False):
        z = [
            r
            for r in samples
            if r["method"] == method
            and r["grip"] == grip
            and (not only or r["object"].startswith("B"))
        ]
        z.sort(key=lambda r: r["object"])
        return np.array([float(r[metric]) for r in z])

    obs = []
    for m, n in [
        ("revision_mean", "fixed_mean"),
        ("revision_mean", "preload_mean"),
        ("revision_hybrid", "revision_mean"),
        ("revision_hybrid", "tcn"),
        ("preload_hybrid", "tcn"),
        ("revision_hybrid", "preload_hybrid"),
        ("revision_hybrid", "no_transfer"),
        ("revision_hybrid", "revision_raw"),
    ]:
        v = vector(n) - vector(m)
        r = np.random.default_rng(20261227).choice(v, size=(10000, 7)).mean(1)
        obs.append(
            {
                "policy": m,
                "rival": n,
                "mean_mm": float(v.mean()),
                "wins": int(np.sum(v > 0)),
                "interval": np.quantile(r, [0.025, 0.975]).tolist(),
            }
        )
    costs = read(root / "receipts.json")
    phases = {}
    for report in costs.values():
        for part in ("predictions", "neural"):
            for phase, times in report[part]["costs"].items():
                row = phases.setdefault(phase, {"wall": 0.0, "cpu": 0.0, "calls": 0})
                row["wall"] += times["wall_s"]
                row["cpu"] += times["cpu_s"]
                row["calls"] += times["calls"]
        if "reference" in report:
            for block in report["reference"]["costs"].values():
                row = phases.setdefault(
                    "deft/rollout", {"wall": 0.0, "cpu": 0.0, "calls": 0}
                )
                row["wall"] += block["wall_s"]
                row["cpu"] += block["cpu_s"]
                row["calls"] += block["batch"]
                load = phases.setdefault(
                    "deft/load", {"wall": 0.0, "cpu": 0.0, "calls": 0}
                )
                load["wall"] += block["load_s"]
                load["cpu"] += block["load_cpu_s"]
                load["calls"] += 1
    for p in ("invalid-radius", "corrected-friction"):
        a = read("results/simulation/" + p + ".json")["sets"]
        print(p, {k: round(float(np.mean([r[k] for r in a])), 3) for k in a[0]})
    print(
        "paired",
        [
            (
                r["policy"],
                r["rival"],
                round(r["mean_mm"], 3),
                np.round(r["interval"], 2).tolist(),
                r["wins"],
            )
            for r in obs
        ],
    )
    print(
        "harness",
        [
            (m, round(vector(m, only=True).mean(), 3))
            for m in (
                "revision_hybrid",
                "fixed_hybrid",
                "preload_hybrid",
                "tcn",
                "deft",
            )
        ],
    )
    print(
        "times",
        {
            k: (round(r["cpu"], 3), r["calls"])
            for k, r in phases.items()
            if k.startswith(("revision", "tcn", "deft", "reconstruction"))
        },
    )
    return {"paired": obs, "costs": phases, "sequences": len(rows), "methods": methods}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    if args.run:
        r = solo(args.run)
        print(
            [
                (
                    x["object"],
                    x["grip"],
                    round(x["isolated_mm"], 2),
                    round(x["batched_mm"], 2),
                    round(x["mean_prediction_change_mm"], 2),
                )
                for x in r
            ]
        )
        dump("results/recorded/isolated.json", r)
    dump("results/recorded/analysis.json", analysis())
