"""Open responses only after verifying all submitted predictions."""

from __future__ import annotations

import csv
import platform
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from forge import lead
from forge.optical import center

from . import data, decision, forecast, metrics, model, monitor, source, strip_score


def write(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        out = csv.DictWriter(f, fields, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def summary(rows):
    out = []
    for group, keys in decision.sets(sorted(rows)).items():
        if not keys:
            continue
        for method in sorted(rows[keys[0]]):
            x = [rows[k][method] for k in keys]
            record = {}
            for label in x[0]:
                values = [r[label] for r in x if r[label] is not None]
                if label == "remote_mm":
                    record["remote_takes"] = len(values)
                if not values:
                    record[label] = None
                    continue
                if label in (
                    "failed",
                    "start_failed",
                    "tp",
                    "fp",
                    "tn",
                    "fn",
                    "near_tp",
                    "near_fp",
                    "near_tn",
                    "near_fn",
                ):
                    record[label] = sum(values)
                else:
                    record[label] = float(np.mean(values))
            out.append({"group": group, "method": method, "takes": len(keys), **record})
    return out


def timing(obs, geometry, answers, pred, refs):
    out = []

    def add(phase, key, vals):
        out.append({"phase": phase, "record": key, **vals})

    for k, v in obs["costs"].items():
        add(k, "all", v)
    for stage in ("decoding", "sensing"):
        for k, v in obs[stage].items():
            add(stage, k, v)
    add("archive", "all", pred["build"])
    add("fit_spring", "all", pred["springs"]["cost"])
    for bundle in ("plain", "optical"):
        for key, t in pred[bundle].items():
            add("fit_" + bundle + "_" + key, "all", t)
    for tag in ("xy_tcn", "cam_tcn"):
        add("train_" + tag, "all", refs["neural"][tag]["cost"])
    for k, v in pred["records"].items():
        add("geometry", k, geometry["records"][k]["cost"])
        for name, vals in v["costs"].items():
            add("predict_" + name, k, vals)
        for stage in ("network", "direct", "prefix"):
            add("reference_" + stage, k, refs["records"][k][stage])
    return out


def calibration(obs, run, dev):
    a = model.memories(data.training(obs, run, dev))
    # Prespecify the definition of low path support without test outcomes.
    distances = []
    for i, rec in enumerate(a):
        peers = a[:i] + a[i + 1 :]
        m = lead.match(rec.trial, peers, False)
        distances.append(float(np.sqrt(m.running[:, -1].min())))
    return a, distances


def transitions(d):
    fields = {}
    for label, diag in d.items():
        # Ignore all transitions that end at or before the first
        # scored tick. A choice made at t=2 can be made by a latch.
        ids = diag["choice"][2:]
        for c, v in enumerate(ids.T):
            changed = np.diff(v) != 0
            law = np.diff(v // model.SLOTS) != 0
            fields[f"{label}_wire{c}_first"] = int(v[0])
            fields[f"{label}_wire{c}_within"] = int((changed & ~law).sum())
            fields[f"{label}_wire{c}_between"] = int(law.sum())
        fields[f"{label}_between"] = int(
            (np.diff(ids // model.SLOTS, axis=0) != 0).sum()
        )
        fields[f"{label}_switches"] = int((np.diff(ids, axis=0) != 0).sum())
    return fields


def explain(p, d, z, y, folder, key, obs, records, threshold):
    i, j = z["query"]
    broad = z["bank"]
    w = z["weights"]
    errors = metrics.length(broad - y[0])[:, :, 1:-1].mean((1, 2)) * 1000.0
    centroid = np.einsum("i,icnd->cnd", w, broad)
    width = np.einsum("i,icn->cn", w, metrics.length(broad - centroid) ** 2)
    m = source.metadata()["records"][key]["tracks"]
    with np.load(folder / m["file"], allow_pickle=False) as h:
        resets = int(h["reset"].sum())
        offset = int(h["source_frames"][0])
    path = float(d["xy"]["best_path_mm"][-1])
    err = np.abs(p["direct"][2:] - p["spring"][2:]) * 1000.0
    mean_distance = (
        metrics.length(np.diff(center(y[:, :, [0, -1]]), axis=0)).sum(0).mean() * 1000.0
    )
    starts = metrics.length(np.array([r.y[1] for r in records]) - y[1])[:, :, 1:-1]
    return {
        "record": key,
        "n": len(y),
        "source_start": offset,
        "resets": resets,
        "peak_jump_mm": float(metrics.length(np.diff(y, axis=0)).max() * 1000.0),
        "fixture_path_mm": float(mean_distance),
        "initial_nearest_mm": float(starts.mean((1, 2)).min() * 1000.0),
        "path_mm": path,
        "far_path": int(path > threshold),
        "instant_match_mm": float(d["xy"]["closest_mm"].mean()),
        "tape_match_mm": float(d["cam"]["best_path_mm"][-1]),
        "turn_low_contrast": obs["records"][key]["low_contrast"],
        **transitions(d),
        "motion_effective": float(d["cam"]["effective"][2:].mean()),
        "routes": len(w),
        "route_effective": float(1.0 / (w @ w)),
        "route_width_mm": float(np.sqrt(width[:, 1:-1].mean()) * 1000.0),
        "route_oracle_mm": float(errors.min()),
        "beam_missing": int(z["fallback"].sum()),
        "query_cable": int(i),
        "query_point": int(j),
        "query_score_mm2": float(z["gain"][i, j - 1] * 1.0e6),
        "spring_peak_difference_mm": float(err.max()) if np.isfinite(err).all() else "",
        "spring_mean_difference_mm": float(metrics.length(err[:, :, 1:-1]).mean())
        if np.isfinite(err).all()
        else "",
    }


def audit(run, folder, dev, documents):
    """Separate integrity pass before loading any held-out response for scoring."""
    obs = documents[0]
    for key in obs["records"]:
        forecast.products(run, key, documents)
        for medium in ("tracks", "videos"):
            meta = source.metadata()["records"][key][medium]
            source.cached(folder / meta["file"], meta)
    for key in data.names(dev)[0]:
        y = data.checked_track(key, folder)
        z = data.retrieve(
            run / "archive" / (key + ".npz"), obs["archive"][key], ("y", "turns")
        )
        if not np.array_equal(z["y"], y):
            raise ValueError("Wrong historical response")


def score(run, dev, folder, report):
    start = data.clock()
    report = Path(report)
    if report.exists() and any(report.iterdir()):
        raise FileExistsError("Use a new report directory")
    docs = forecast.manifests(run, dev)
    obs, _geometry, answers, pred, refs = docs
    registered = monitor.manifest(run, dev)
    scatter = strip_score.audit(run, registered)
    projection = data.project(obs, run).map
    extras = {}
    readings = []
    diagnostics = []
    audit(run, folder, dev, docs)
    archive, distances = calibration(obs, run, dev)
    cutoff = float(np.median(distances))
    full = {}
    details = []
    for k in obs["records"]:
        p, r, d, z = forecast.products(run, k, docs)
        y = data.checked_track(k, folder)
        if not np.array_equal(p[model.PRIMARY][:2], y[:2]) or not np.array_equal(
            p[model.PRIMARY][:, :, [0, -1]], y[:, :, [0, -1]]
        ):
            raise ValueError("Initial conditions or endpoints differ")
        for method, site in forecast.sites(z).items():
            ref = answers["records"][k][method]
            point = data.retrieve(
                run / "answers" / method / (k + ".npz"), ref, ("point",)
            )["point"]
            if not np.array_equal(y[0][site], point):
                raise ValueError("Invalid extra measurement")
        known = metrics.before(y)
        if not np.allclose(known["pairs"], metrics.reference(y), rtol=0, atol=1.0e-7):
            raise ValueError("Proximity implementations disagree")
        full[k] = {name: metrics.evaluate(v, y, known) for name, v in p.items()}
        for name, v in r.items():
            full[k][name] = {
                **metrics.evaluate(v, y, known),
                **metrics.location(v[0], y[0], forecast.sites(z).values()),
            }
        details.append(explain(p, d, z, y, folder, k, obs, archive, cutoff))
        extras[k], sensor, visual = strip_score.assess(
            run, docs, registered, k, y, known, projection, scatter
        )
        readings.extend(sensor)
        diagnostics.extend(visual)
        print("scored", k, flush=True)
    report.mkdir(parents=True, exist_ok=True)
    write(
        report / "takes.csv",
        [
            {"record": k, "method": m, **r}
            for k, t in full.items()
            for m, r in sorted(t.items())
        ],
    )
    write(report / "means.csv", summary(full))
    write(report / "diagnostics.csv", details)
    write(
        report / "fixture_quality.csv",
        [
            {"record": k, **r}
            for k, take in obs["records"].items()
            for r in take["health"]
        ],
    )
    dump(report / "initialization.json", decision.initialization(full, dev))
    strip_score.store(report, extras, readings, diagnostics, dev, write, summary)
    costs = timing(*docs) + strip_score.timings(registered)
    costs.append({"phase": "audit_score", "record": "all", **data.elapsed(start)})
    write(report / "costs.csv", costs)
    verdict = decision.decide(full, dev)
    for k in ("switching", "corrected_switching"):
        n = sum(row["cam_between"] > 0 for row in details)
        verdict[k]["clips_changing_law"] = n
        verdict[k]["checks"]["law_change"] = n >= 16
        if not dev:
            verdict[k]["pass"] &= n >= 16
    dump(report / "decision.json", verdict)
    dump(
        report / "receipt.json",
        {
            "dev": dev,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": refs["torch"],
            "methods": read(run / "context.json")["methods"],
            "seals": {
                k: digest(run / (k + ".json"))
                for k in (
                    "observations",
                    "routes",
                    "answers",
                    "predictions",
                    "references",
                    "monitored",
                )
            },
            "unique_windows": obs["unique_windows"],
            "calibration_distance_mm": distances,
            "median_threshold_mm": cutoff,
            "spring_grid": pred["springs"]["indices"],
            "settings": pred["parameters"],
            "neural": {
                m: {k: v for k, v in r.items() if k != "cost"}
                for m, r in refs["neural"].items()
            },
            "trials": len(full),
            "forecast_methods": len(model.RIVALS) + len(model.SPECIAL),
            "image_methods": len(forecast.ROUTES) + len(forecast.QUERIES),
            "frames": sum(r["n"] - 2 for r in details),
            "includes_raw_data": False,
        },
    )
