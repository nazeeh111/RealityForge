"""Post-hoc decompositions of the recorded errors and cross-engine probe failures.

Reads sealed files for interpretation only. Never changes a predictor, plan
or a test criterion. Public outputs contain aggregates, no track samples.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, inputs, read
from experiments.fixture_decision import TASKS, costs, responses
from experiments.fixture_run import LOCK, check_receipt, masked
from forge.sources import TEST


def avg(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def motion(run):
    summaries = {}
    grouping = defaultdict(list)
    total = Counter()
    for name in TEST:
        root = run / "predictions" / name
        rec = read(root / "predictions.json")
        if rec["inputs"] != digest(run / "input" / name / "index.json"):
            raise ValueError("Forecast version changed")
        source = run / "outcome" / name
        data = read(source / "sources.json")["targets"]
        tgroup = defaultdict(list)
        winners = rec["fit"]["revision"]
        choices = winners["members"]
        for index, trial in inputs(run / "input" / name)[2]:
            key = index["id"]
            rp = root / (key + ".npz")
            truth = source / (key + ".npz")
            if (
                digest(rp) != rec["files"][key]
                or digest(truth) != data[int(key)]["response"]
            ):
                raise ValueError("Mismatched motion files")
            with np.load(truth, allow_pickle=False) as a:
                y = a["y"]
            free = trial.free
            with np.load(rp, allow_pickle=False) as z:
                for family in ("fixed", "preload", "revision"):
                    pre = z[family + "_mean"]
                    linear = z[family + "_linear"]
                    final = z[family + "_hybrid"]
                    err = (y - pre)[2:, free] * 1000
                    step = (linear - pre)[2:, free] * 1000
                    metric = (final - linear)[2:, free] * 1000
                    residual = err - step

                    def dot(a, b):
                        return np.sum(a * b, axis=-1).mean()

                    physical = dot(err, err)
                    removed = 2 * dot(err, step)
                    spent = dot(step, step)
                    projection = 2 * dot(residual, metric) - dot(metric, metric)
                    corrected = dot(err - step - metric, err - step - metric)
                    np.testing.assert_allclose(
                        physical - removed + spent - projection,
                        corrected,
                        atol=1.0e-8,
                        rtol=1.0e-12,
                    )
                    dist = np.linalg.norm(err - step - metric, axis=2)
                    adjustment = np.linalg.norm(step, axis=-1)
                    old = np.linalg.norm(err, axis=2)
                    tgroup[index["grip"], family].append(
                        {
                            "mechanical_mm2": physical,
                            "alignment_mm2": removed,
                            "motion_mm2": spent,
                            "projection_gain_mm2": projection,
                            "corrected_mm2": corrected,
                            "step_mm": adjustment.mean(),
                            "final_mm": dist.mean(),
                            "local_improved_fraction": np.mean(dist < old),
                            "clip_improved": float(dist.mean() < old.mean()),
                            "clip_rms_ratio": np.sqrt(corrected / physical),
                            "clip_cosine": dot(err, step)
                            / max(1.0e-15, np.sqrt(physical * spent)),
                            "peak_tail_mm": float(dist[-100:].max()),
                            "over50_fraction": float((dist > 50.0).mean()),
                        }
                    )
        summary = {}
        for (grip, family), v in tgroup.items():
            z = avg(v)
            summary.setdefault(grip, {})[family] = z
            grouping[grip, family].append(z)
            total[grip + "_" + family] += sum(row["clip_improved"] for row in v)
        summaries[name] = {
            "by_regime": summary,
            "best_revision": winners["structures"][0],
            "features": winners["validation"][1],
            "distinct_structures": len({tuple(x) for x in winners["structures"]}),
            "bend_rate_range": [
                float(min(m["bend"] for m in choices)),
                float(max(m["bend"] for m in choices)),
            ],
        }
    groups = defaultdict(dict)
    for (g, f), v in grouping.items():
        groups[g][f] = avg(v)
    return {
        "per_object": summaries,
        "equal_object": groups,
        "clips_improved": dict(total),
    }


def fixture(run):
    # Do not infer validity of the prior mixture from one specimen. We can
    # falsify its per-world error set if *no* listed entry covers a scene.
    seal = read(run / "sealed.json")
    if seal["lock"] != digest(LOCK) or len(seal["files"]) != 12:
        raise ValueError("Wrong simulation")
    groups = defaultdict(list)
    for i in range(12):
        key = f"{i:03d}"
        dest = run / "forecast" / key
        src = run / "input" / key
        if digest(dest / "receipt.json") != seal["files"][i]:
            raise ValueError("Changed simulation")
        check_receipt(src, dest, seal["lock"])
        plan = read(dest / "policies.json")
        t = masked(src)[0]
        with np.load(dest / "unfitted.npz", allow_pickle=False) as data:
            x = data["x"]
        possible = responses(x)
        for support in ("none", "plane", "ball", "rail"):
            gate = run / "oracle" / key / support
            if read(gate / "index.json")["sim"] != digest(gate / "result.npz"):
                raise ValueError("Modified oracle")
            with np.load(gate / "result.npz", allow_pickle=False) as data:
                truth = data["xyz"]
            observed = responses(truth[:, None])[:, 0]
            for task, policy in zip(TASKS, plan, strict=True):
                if tuple(policy["task"]) != task:
                    raise ValueError("Wrong precommitted decision")
                loss = costs(x[3:], t, task)
                actual = costs(truth[3:, None], t, task)[:, 0]
                for method in ("guarded", "nominal", "robust"):
                    k, threshold, no, yes = policy[method]
                    ids = np.unique([policy["none"], no, yes])
                    d = np.max(abs(loss - actual[:, None]), axis=0)
                    e = np.max(abs(loss[ids] - actual[ids, None]), axis=0)
                    z = np.abs(possible[k] - observed[k])
                    # No additional readout assumption when the policy is constant.
                    weight = float(
                        np.clip(0.5 + (observed[k] - threshold) / 12.0, 0.0, 1.0)
                    )
                    improvement = actual[policy["none"]] - (
                        weight * actual[yes] + (1 - weight) * actual[no]
                    )
                    if no == yes:
                        continue
                    stats = {
                        "cost_admissible": float(np.min(d) <= 4.0),
                        "cost_and_read_admissible": float(
                            np.any((d <= 4.0) & (z <= 12.0))
                        ),
                        "chosen_only_admissible": float(
                            np.any((e <= 4.0) & (z <= 12.0))
                        ),
                        "nearest_max_cost_error_mm": d.min(),
                        "mean_improvement_mm": improvement,
                        "helped": float(improvement > 1.0e-6),
                        "hurt": float(improvement < -1.0e-6),
                    }
                    groups[("rail" if support == "rail" else "known"), method].append(
                        stats
                    )
    return {
        s + "_" + method: {"active_decisions": len(v), **avg(v)}
        for (s, method), v in groups.items()
    }


def counts():
    with open("results/recorded/sequences.csv") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for family in ("revision_hybrid", "preload_hybrid", "tcn", "deft", "rigid"):
        for regime in ("ends", "middle"):
            v = [r for r in rows if r["grip"] == regime and r["method"] == family]
            hits = np.array([[int(x["breach"]), int(x["alarm"])] for x in v], bool)
            y, q = hits.T
            groups[family + "_" + regime] = {
                "clips": len(v),
                "tp": int((q & y).sum()),
                "fn": int((~q & y).sum()),
                "fp": int((q & ~y).sum()),
                "tn": int((~q & ~y).sum()),
                "selected_final_frame": sum(int(x["online_frame"]) == 499 for x in v),
                "worst_mm": float(max(float(x["mm"]) for x in v)),
            }
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recorded", type=Path, default=Path("work/experiment"))
    p.add_argument("--fixture", type=Path, default=Path("work/fixture"))
    p.add_argument("--out", type=Path, default=Path("work/diagnostics.json"))
    args = p.parse_args()
    data = {
        "post_hoc": True,
        "motion": motion(args.recorded),
        "fixture": fixture(args.fixture),
        "scheduling": counts(),
    }
    dump(args.out, data)
    for key, s in data["motion"]["equal_object"].items():
        print(
            key,
            [
                (
                    k,
                    [
                        round(x[y], 2)
                        for y in (
                            "mechanical_mm2",
                            "alignment_mm2",
                            "motion_mm2",
                            "projection_gain_mm2",
                            "corrected_mm2",
                            "clip_cosine",
                        )
                    ],
                )
                for k, x in s.items()
            ],
        )
    print("guarded", data["fixture"]["known_guarded"])
    print("scheduling", data["scheduling"]["revision_hybrid_ends"])


if __name__ == "__main__":
    main()
