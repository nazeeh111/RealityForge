"""Recompute the public study decisions using only the distributed numbers.

Designed for independent inspection on a CPU without source datasets or
external model dependencies. Exit nonzero on incomplete pairs or drift.
"""

from __future__ import annotations

import csv
import math

import numpy as np

from benchmarks.io import digest, freeze_files, read
from benchmarks.predict import DEFAULT_METHODS, PRIMARY, RIVALS
from experiments.fixture_run import LOCK as FIXTURE_LOCK
from experiments.fixture_run import freeze
from forge.endpoint import METHODS
from forge.sources import ROOT, TEST
from scripts import replication as repeat
from scripts.markerless import LOCK as CAMERA_LOCK
from scripts.markerless import ROSTER as CAMERA_ROSTER
from scripts.markerless import frozen

BASE = ROOT / "results"


def validate_files():
    if (
        freeze_files() != read(ROOT / "benchmarks/lock.json")
        or frozen() != read(CAMERA_LOCK)
        or freeze() != read(FIXTURE_LOCK)
        or repeat.freeze() != read(repeat.LOCK)
    ):
        raise ValueError("Changed source or protocol")
    if not set(TEST).issubset(read(ROOT / "benchmarks/roster.json")):
        raise ValueError("Missing test object")


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def keymap(rows, columns):
    pairs = {tuple(r[k] for k in columns): r for r in rows}
    if len(pairs) != len(rows):
        raise ValueError("Duplicated row")
    return pairs


def close(x, y, atol=2.0e-6):
    if not math.isclose(float(x), float(y), abs_tol=atol, rel_tol=1.0e-8):
        raise ValueError(f"Summary differs: {x} vs {y}")


def paired(primary, competitors, reps, seed):
    g = np.random.default_rng(seed)
    ix = g.choice(np.arange(len(primary)), size=(reps, len(primary)), replace=True)
    z = competitors[:, ix].mean(2).min(0) - primary[ix].mean(1)
    return np.quantile(z, [0.025, 0.975])


def recorded():
    root = BASE / "recorded"
    forecast = keymap(
        table(root / "sequences.csv"), ("object", "clip", "grip", "method")
    )
    roster = read(ROOT / "benchmarks/roster.json")
    objects = keymap(table(root / "objects.csv"), ("object", "grip", "method"))
    averages = keymap(table(root / "averages.csv"), ("grip", "method"))
    keys = [
        (name, f"{i:03d}", "middle" if "_mid_clamp/" in label else "ends")
        for name in TEST
        for i, label in enumerate(roster[name]["targets"])
    ]
    methods = (*DEFAULT_METHODS, "tcn", "deft")
    expected = {
        k + (m,) for k in keys for m in methods if m != "deft" or k[0].startswith("B")
    }
    if expected != forecast.keys():
        raise ValueError("Incomplete first experiment")
    if len(keys) != 169 or sum(k[2] == "ends" for k in keys) != 139:
        raise ValueError("Changed eligibility")
    if any(v.get("failure") for v in forecast.values()):
        raise ValueError("Unexpected failed row")
    for name, grip, m in objects:
        clips = [forecast[k + (m,)] for k in keys if k[0] == name and k[2] == grip]
        for metric in (
            "mm",
            "trigger_mm",
            "online_mm",
            "edge_mm",
            "late_mm",
            "response_mm",
            "boundary_deg",
        ):
            close(
                np.mean([float(r[metric]) for r in clips]),
                objects[name, grip, m][metric],
            )
    for (grip, m), v in averages.items():
        z = [
            r
            for (obj, kind, method), r in objects.items()
            if grip == kind and m == method
        ]
        for metric in (
            "mm",
            "trigger_mm",
            "online_mm",
            "edge_mm",
            "late_mm",
            "response_mm",
            "boundary_deg",
        ):
            close(np.mean([float(r[metric]) for r in z]), v[metric])

    def vec(m, field="mm"):
        return np.array([float(objects[n, "ends", m][field]) for n in TEST])

    mat = np.asarray([vec(m) for m in RIVALS])
    base = RIVALS[int(np.argmin(mat.mean(1)))]
    x = vec(PRIMARY)
    z = vec(base) - x
    ci = paired(x, mat, 10000, 20261227)
    trigger = float(np.mean(vec(PRIMARY, "trigger_mm") - vec(base, "trigger_mm")))
    passed = bool(
        z.mean() >= 2
        and z.mean() >= 0.10 * vec(base).mean()
        and (z > 0).sum() >= 5
        and ci[0] > 0
        and trigger <= 2
    )
    d = read(root / "decision.json")
    if d["passed"] != passed or d["best"] != base or d["wins"] != int((z > 0).sum()):
        raise ValueError("Primary decision mismatch")
    np.testing.assert_allclose(ci, d["ci"], atol=2.0e-6)
    close(z.mean(), d["gain_mm"])
    close(trigger, d["trigger_increase_mm"])
    for j, name in enumerate(TEST):
        keep = np.arange(len(TEST)) != j
        close(d["leave_out_mm"][name], min(mat[:, keep].mean(1)) - x[keep].mean())
    print(
        "Recorded",
        len(keys),
        "sequences,",
        len(forecast),
        "scores,",
        base,
        round(vec(base).mean(), 4),
        "vs",
        round(x.mean(), 4),
        "pass",
        passed,
    )


def camera():
    root = BASE / "markerless"
    rows = keymap(table(root / "sequences.csv"), ("object", "key", "method"))
    means = keymap(table(root / "means.csv"), ("method",))
    detail = keymap(table(root / "objects.csv"), ("object", "method"))
    roster = read(CAMERA_ROSTER)
    pairs = {(i["object"], i["key"], m) for i in roster for m in METHODS}
    if pairs != rows.keys() or len(roster) != 325 or len(METHODS) != 82:
        raise ValueError("Missing camera results")
    if any(r.get("failure") for r in rows.values()):
        raise ValueError("Unexpected camera failures")
    for m in METHODS:
        for name in ("rope", "wire"):
            selected = [rows[name, r["key"], m] for r in roster if r["object"] == name]
            for k in ("mm", "trigger_mm", "response_mm", "edge_mm"):
                close(np.mean([float(r[k]) for r in selected]), detail[name, m][k])
        for k in ("mm", "trigger_mm", "response_mm", "edge_mm"):
            close(
                0.5 * (float(detail["rope", m][k]) + float(detail["wire", m][k])),
                means[m,][k],
            )
    d = read(root / "decision.json")
    primary = "mixed_transfer"
    rival = min(
        (m for m in METHODS if m != primary), key=lambda m: float(means[m,]["mm"])
    )
    delta = np.array(
        [
            float(detail[n, rival]["mm"]) - float(detail[n, primary]["mm"])
            for n in ("rope", "wire")
        ]
    )
    extra = float(means[primary,]["trigger_mm"]) - float(means[rival,]["trigger_mm"])
    close(delta.mean(), d["gain_mm"])
    passed = bool(
        delta.min() > 0
        and delta.mean() >= 2
        and delta.mean() >= 0.10 * float(means[rival,]["mm"])
        and extra <= 2
    )
    if d["passed"] != passed or d["strongest"] != rival:
        raise ValueError("Camera decision mismatch")
    print(
        "Markerless",
        len(roster),
        "clips,",
        len(rows),
        "scores,",
        rival,
        round(float(means[rival,]["mm"]), 4),
        "vs",
        round(float(means[primary,]["mm"]), 4),
        "pass",
        passed,
    )


def replication():
    root = BASE / "replication"
    rows = keymap(table(root / "sequences.csv"), ("key", "method"))
    roster = read(repeat.ROSTER)
    evidence = read(root / "integrity.json")
    refs = keymap(evidence["observed"], ("key",))
    means = keymap(table(root / "means.csv"), ("method",))
    expected = {(i["key"], m) for i in roster for m in METHODS}
    keys = {i["key"] for i in roster}
    if len(roster) != 44 or expected != rows.keys() or len(means) != len(METHODS):
        raise ValueError("Incomplete replication scores")
    if (
        evidence["replication"] != digest(repeat.LOCK)
        or evidence["seal"]["lock"] != digest(CAMERA_LOCK)
        or evidence["seal"]["receipts"].keys() != keys
        or len(refs) != len(keys)
    ):
        raise ValueError("Different replication inventory")
    if any(r.get("failure") for r in rows.values()):
        raise ValueError("Unexpected replication failures")
    overlap = 0
    for item in roster:
        k = item["key"]
        ref = refs[k,]
        if any(item[col] != ref[col] for col in item):
            raise ValueError("Source mismatch")
        overlap += ref["overlap_original"]
        for m in METHODS:
            r = rows[k, m]
            if int(r["chunk"]) != item["chunk"] or int(r["frames"]) != ref["frames"]:
                raise ValueError("Chunk or horizon mismatch")

    def vec(m, metric="mm"):
        return np.array([float(rows[r["key"], m][metric]) for r in roster])

    for m in METHODS:
        if int(means[m,]["failures"]):
            raise ValueError("Unexpected reported failure")
        for metric in means[m,]:
            if metric not in ("method", "failures"):
                close(vec(m, metric).mean(), means[m,][metric], atol=1.0e-10)
    losses = {m: vec(m).mean() for m in METHODS}
    candidate = "cross_memory_both_gated"
    single = min(("cross_memory_pin_gated", "cross_memory_clamp_gated"), key=losses.get)
    other = min((m for m in METHODS if m != candidate), key=losses.get)
    rank = 1 + sum(x < losses[candidate] for x in losses.values())
    diff = vec(single) - vec(candidate)
    lag = vec(candidate, "trigger_mm").mean() - vec(single, "trigger_mm").mean()
    chunks = np.array([i["chunk"] for i in roster])
    gains = {str(a): diff[chunks == a].mean() for a in np.unique(chunks)}
    wins = sum(i > 0 for i in gains.values())
    gap = losses[candidate] - losses[other]
    ok = bool(
        overlap == 0
        and diff.mean() >= max(2, 0.1 * losses[single])
        and wins > len(gains) / 2
        and lag <= 2
        and gap <= 2
    )
    d = read(root / "decision.json")
    if (
        d["candidate"],
        d["single"],
        d["strongest_alternative"],
        d["rank"],
        d["shared_windows"],
        d["passed"],
    ) != (candidate, single, other, rank, overlap, ok):
        raise ValueError("Replication decision mismatch")
    if len(gains) != 18 or gains.keys() != d["chunks"].keys():
        raise ValueError("Missing replication chunks")
    for k, v in gains.items():
        close(v, d["chunks"][k])
    close(diff.mean(), d["improvement_mm"])
    close(gap, d["vs_best_extra_mm"])
    close(lag, d["trigger_increase_mm"])
    print(
        "Reserved wire",
        len(keys),
        "clips,",
        len(rows),
        "scores, rank",
        rank,
        "wins",
        wins,
        "of",
        len(gains),
        "pass",
        ok,
    )


def fixture():
    from experiments.fixture_score import analyze

    root = BASE / "fixture"

    def convert(row):
        out = {}
        for k, v in row.items():
            if v == "":
                continue
            if k in ("surface", "method", "action"):
                out[k] = v
            elif k in (
                "specimen",
                "marker",
                "dy_mm",
                "z_mm",
                "tp",
                "fp",
                "fn",
                "tn",
                "onset_ms",
            ):
                out[k] = int(v)
            else:
                out[k] = float(v)
        return out

    rows = list(map(convert, table(root / "trials.csv")))
    plans = list(map(convert, table(root / "decisions.csv")))
    val = analyze(rows, plans, 12)
    expected = read(root / "summary.json")
    if any(v != expected[k] for k, v in val.items()):
        raise ValueError("Cross-engine scores differ")
    control = {
        (r["specimen"], r["surface"], r["action"]): r
        for r in rows
        if r["method"] == "parked"
    }
    for r in rows:
        if r["method"] == "switch":
            other = control[r["specimen"], r["surface"], r["action"]]
            close(r["mm"], other["mm"], 1.0e-10)
            if any(r[k] != other[k] for k in ("tp", "fp", "tn", "fn")):
                raise ValueError("Fixed graph control mismatch")
    print(
        "Simulated",
        len(control),
        "sequences,",
        len(rows),
        "scores,",
        len(plans),
        "decisions, pass",
        val["known_surface_comparison"]["passed"],
    )


def branches():
    from experiments.branches import data
    from experiments.branches.evaluate import ARMS, MEASURE
    from experiments.branches.fit import (
        METHODS as fork_methods,
    )
    from experiments.branches.fit import (
        PRIMARY as fork_primary,
    )

    if data.frozen() != read(data.LOCK):
        raise ValueError("Additional method lock changed")
    root = BASE / "branches"
    inventory = read(data.ROSTER)
    refs = {r["key"]: r for r in inventory if r["role"] == "test"}
    rows = keymap(table(root / "sequences.csv"), ("key", "method"))
    aggregate = keymap(table(root / "conditions.csv"), ("group", "stratum", "method"))
    avg = keymap(table(root / "primary.csv"), ("method",))
    audit = read(root / "integrity.json")
    d = read(root / "decision.json")
    groups = data.GROUPS
    if (
        len(refs) != 249
        or len(rows) != 17517
        or len(ARMS) != 66
        or {x[0] for x in avg} != set(ARMS)
    ):
        raise ValueError("Wrong fork inventory")
    if (
        audit["lock"] != digest(data.LOCK)
        or [x["key"] for x in audit["targets"]] != list(refs)
        or any(z["receipts"].keys() != refs.keys() for z in audit["seals"].values())
        or set(audit["seals"]) != {"open", "sensor"}
    ):
        raise ValueError("Wrong forecast and outcome pairing")
    trials = {}
    for k, q in refs.items():
        group = q["group"]
        trials.setdefault((group, q["stratum"]), []).append(k)
        stats = audit["fit"][group]["stats"]
        count = 4 if group == groups[0] else 5
        np.testing.assert_allclose(
            np.mean(stats["held_out_mm"], axis=(0, 1)), stats["mean_mm"]
        )
        site = int(np.argmin(stats["mean_mm"]))
        spread = int(np.argmax(stats["spread_m2"]))
        if (site, spread) != (stats["slot"], stats["spread_slot"]):
            raise ValueError("Different measurement policy")
        for method in (*ARMS, *(f"site_{a}" for a in range(count))):
            row = rows[k, method]
            if (row["group"], row["stratum"], int(row["chunk"])) != (
                group,
                q["stratum"],
                q["chunk"],
            ):
                raise ValueError("Source condition mismatch")
        if not rows[k, "sensor_" + fork_primary].get("failure"):
            for field in MEASURE:
                result = [float(rows[k, f"site_{j}"][field]) for j in range(count)]
                close(rows[k, "uniform"][field], np.mean(result))
                close(rows[k, "spread"][field], result[spread])
                close(rows[k, "sensor_" + fork_primary][field], result[site])
    failures = sum(bool(r.get("failure")) for r in rows.values())
    if failures != d["failures"]:
        raise ValueError("Wrong number of failed estimates")
    for (group, regime, m), row in aggregate.items():
        subset = [rows[k, m] for k in trials[group, regime]]
        if len(subset) != int(row["n"]) or sum(
            bool(r.get("failure")) for r in subset
        ) != int(row["failures"]):
            raise ValueError("Condition count mismatch")
        for field in MEASURE:
            close(row[field], np.mean([float(r[field]) for r in subset]))
    for (m,), z in avg.items():
        for field in MEASURE:
            close(
                z[field],
                np.mean([float(aggregate[g, "2sec", m][field]) for g in groups]),
            )

    def rank(m):
        return float(avg[m,]["mm"])

    def check_pair(name, candidate, rival):
        verdict = d[name]
        changes = []
        for g in groups:
            changes.append(
                float(aggregate[g, "2sec", rival]["mm"])
                - float(aggregate[g, "2sec", candidate]["mm"])
            )
        pairs = {}
        for k, x in refs.items():
            if x["stratum"] == "2sec":
                key = x["group"] + "-" + str(x["chunk"])
                pairs.setdefault(key, []).append(
                    float(rows[k, rival]["mm"]) - float(rows[k, candidate]["mm"])
                )
        if (
            verdict["candidate"] != candidate
            or verdict["reference"] != rival
            or pairs.keys() != verdict["chunks"].keys()
        ):
            raise ValueError("Mismatched fork comparison")
        gap = rank(rival) - rank(candidate)
        cam = float(avg[candidate,]["trigger_mm"]) - float(avg[rival,]["trigger_mm"])
        wins = sum(bool(np.mean(x) > 0) for x in pairs.values())
        for key, pair in pairs.items():
            close(np.mean(pair), verdict["chunks"][key])
        close(verdict["gain_mm"], gap)
        close(verdict["trigger_change_mm"], cam)
        close(verdict["wins"], wins)
        np.testing.assert_allclose(changes, verdict["group_gains_mm"])
        ok = not failures and 2 * wins > len(pairs) and min(changes) > 0
        if name == "placement":
            return (
                ok
                and gap >= 1
                and rank(candidate) <= min(rank("central"), rank("spread"))
            )
        return ok and gap >= max(2, 0.10 * rank(rival)) and cam <= 2

    original = "open_" + fork_primary
    measured = "sensor_" + fork_primary
    candidates = [m for m in fork_methods if not m.startswith("revision_")]
    strong = min(["open_" + m for m in candidates], key=rank)
    sensor = min(["sensor_" + m for m in candidates], key=rank)
    per_group = [
        min(float(aggregate[g, "2sec", "open_" + m]["mm"]) for m in candidates)
        - float(aggregate[g, "2sec", original]["mm"])
        for g in groups
    ]
    revision = check_pair("open", original, strong) and min(per_group) > 0
    value = check_pair("measurement", measured, original)
    where = check_pair("placement", measured, "uniform")
    check_pair("same_sensor", measured, sensor)
    for name in ("spread", "central", "placebo"):
        check_pair(
            "vs_" + name, measured, name if name != "placebo" else "sensor_placebo"
        )
    if (revision, value, where) != (
        d["structure_passed"],
        d["measurement_passed"],
        d["placement_passed"],
    ):
        raise ValueError("Fork decisions differ")
    print(
        "Double forks",
        len(refs),
        "sequences,",
        len(rows),
        "scores, structure",
        revision,
        "measurement",
        value,
        "placement",
        where,
    )


def depth():
    from scripts import rope_depth as test

    root = BASE / "depth"
    raw = root / "geometry.json"
    geo, report = read(raw), read(root / "summary.json")
    if (
        test.lock() != read(test.LOCK)
        or geo["lock"] != digest(test.LOCK)
        or geo["source_rev"] != test.REV
        or report["geometry_sha256"] != digest(raw)
        or any(geo[k] != report[k] for k in geo)
        or set(geo["inputs"])
        != {f"{folder}/{k}" for folder, z in test.FILES.items() for k in z}
        or geo["motion_evidence"] != "simulation only"
    ):
        raise ValueError("Incorrect static evidence or decision ordering")
    for q in (geo["source"], report["development"]):
        if (
            not 100
            <= q["scored_pixels"]
            <= q["withheld"]
            <= q["foreground_pixels"] - q["fit_pixels"]
        ):
            raise ValueError("Invalid pixel split")
        for method in ("corrected", "surface", "recentered", "ray_shift"):
            w = q[method]
            v = w["visible"]
            if (
                q["scored_pixels"] != v["ray_hits"] + v["misses"]
                or not 0 <= w["median_mm"] <= w["p90_mm"]
                or not 0 <= v["truncated_mm"] <= 2 * q["radius_mm"]
            ):
                raise ValueError("Inconsistent tube score")
    s = geo["source"]
    best = min(("ray_shift", "surface", "recentered"), key=lambda k: s[k]["median_mm"])
    a, b = s["corrected"], s[best]
    gain = b["median_mm"] - a["median_mm"]
    close(gain, geo["decision"]["gain_mm"])
    iou = max(s[p + "_mask_iou"] for p in ("ray", "surface", "recentered"))
    passed = (
        gain >= max(0.5, 0.1 * b["median_mm"])
        and a["p90_mm"] <= b["p90_mm"]
        and a["visible"]["truncated_mm"] <= b["visible"]["truncated_mm"]
        and s["mask_iou"] >= iou - 0.02
    )
    if best != geo["decision"]["reference"] or passed != geo["decision"]["passed"]:
        raise ValueError("Different static decision")
    p = report["planning"]
    if p["actions"] != 50 or len(p["checks"]["members"]) != 4:
        raise ValueError("Incomplete grip path scores")
    for k in ("hold", "direct", "searched"):
        if len(p[k]["member_mm"]) != 4:
            raise ValueError("Wrong number of models")
        close(p[k]["max_mm"], max(p[k]["member_mm"]))
        if p["searched"]["max_mm"] > p[k]["max_mm"]:
            raise ValueError("Search discarded a better path")
    close(
        report["development"]["start_arc_mm"] - s["start_arc_mm"],
        p["checks"]["length_gap_mm"],
    )
    print(
        "Depth",
        s["scored_pixels"],
        "withheld samples, pass",
        passed,
        "and",
        p["actions"],
        "simulated paths",
    )


def geometry_checks():
    g = read(BASE / "exploratory/geometry-limits.json")
    plan = read(BASE / "depth/summary.json")["planning"]
    if not g["post_hoc"] or len(bytes.fromhex(g["world_sha256"])) != 32:
        raise ValueError("No world identity")
    if {k: len(v) for k, v in g["cases"].items()} != {
        "original": 5,
        "reverse": 1,
        "yaw": 1,
        "both": 1,
    }:
        raise ValueError("Incomplete registration sensitivity")
    for rows in g["cases"].values():
        for q in rows:
            if not 0 <= q["lower_mm"] <= q["upper_mm"] or q["extension_percent"] != 5:
                raise ValueError("Wrong extension interval")
            close(q["gap_mm"], q["upper_mm"] - q["lower_mm"])
    if [z["label"] for z in g["same_path"]] != ["off", "fitted", "tangent", "lower"]:
        raise ValueError("Missing plane sensitivity")
    for row in g["same_path"]:
        close(row["worst_mm"], max(q["error_mm"] for q in row["members"]))
        if len(row["members"]) != 4:
            raise ValueError("Wrong number of support models")
    off = g["same_path"][0]
    for j, q in enumerate(off["members"]):
        close(q["error_mm"], plan["searched"]["member_mm"][j])
        close(
            q["peak_extension"], plan["checks"]["members"][j]["peak_stretch_fraction"]
        )
    print(
        "Geometry sensitivity",
        sum(map(len, g["cases"].values())),
        "brackets and 4 support settings",
    )


def repair():
    from scripts.branch_repair import summarize

    r = read(BASE / "exploratory/recovery.json")
    if (
        r["post_hoc"] is not True
        or r["original"] != digest(BASE / "branches/decision.json")
        or r["trial"] != "branched_rope-2sec-006-002"
    ):
        raise ValueError("Changed post hoc repair scope")
    for mode, values in summarize(r["repair"]).items():
        for key, v in values.items():
            ref = r["diagnostic"][mode][key]
            for field, score in v["mean"].items():
                close(score, ref["mean"][field])
                for g, u in v["groups"].items():
                    close(u[field], ref["groups"][g][field])
    q = r["repair"]
    a, b = q["candidates"]
    close(4 * q["ranking_radius_mm"], b["offset_mm"] - a["offset_mm"])
    vals = r["leave_one_out"].values()
    print(
        "Post hoc ranking",
        sum(z["correct"] for z in vals),
        "of",
        sum(z["count"] for z in vals),
    )


def grip_sensitivity():
    from scripts.drive_audit import check

    rows = table(BASE / "exploratory/grip/sensitivity.csv")
    check(rows)
    known = keymap(table(BASE / "touch/quality.csv"), ("case", "surface"))
    for r in rows:
        if (int(r["substeps"]), int(r["inertia_kg"]), float(r["friction_scale"])) != (
            20,
            10000,
            1.0,
        ):
            continue
        reference = known[r["case"], "plane"]
        for a, b in [
            ("peak_N", "force_N"),
            ("grip_mm", "max_tip_mm"),
            ("accel_m_s2", "accel_m_s2"),
        ]:
            close(r[a], reference[b], 1.0e-12)


if __name__ == "__main__":
    from scripts.camera_audit import check as sensitivity
    from scripts.check_blends import check as blends
    from scripts.check_board import check as board
    from scripts.check_channel import check as channel
    from scripts.check_clearance import check as clearance
    from scripts.check_delivery import check as delivery
    from scripts.check_elastica import verify as elastica
    from scripts.check_expansion import check as expansion
    from scripts.check_field import check as field
    from scripts.check_force import check as force
    from scripts.check_offset import check as offset
    from scripts.check_regrasp import check as regrasp
    from scripts.check_sides import check as sides
    from scripts.check_support import verify as support
    from scripts.check_sweep import checks as scheduled
    from scripts.check_touch import check as touch
    from scripts.check_video import check as video
    from scripts.force_limits import check as limits
    from scripts.matched_report import check as matched_noise
    from scripts.probe_opportunity import check as opportunity

    validate_files()
    recorded()
    camera()
    replication()
    fixture()
    branches()
    depth()
    geometry_checks()
    repair()
    scheduled()
    channel()
    delivery()
    force()
    limits()
    matched_noise()
    regrasp()
    elastica()
    board()
    video(board=BASE / "board")
    sensitivity()
    field()
    touch()
    grip_sensitivity()
    clearance()
    opportunity()
    sides()
    offset()
    support()
    expansion()
    blends()
