"""Retrospective control and failure analysis after verifying prediction receipts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.board import data, decision, evaluate, metrics, ray_audit, strip_score
from experiments.video import run as video_run
from forge import field, optical, strip
from forge.sources import DEFAULT

from . import run

PILOT = ("20261021_170550", "20261026_125511", "20261026_130441", "20261028_101001")
QUESTIONS = {
    "ridge": ("joint", ("baseline",), "mm"),
    "opening": ("joint", ("baseline",), "start_mm"),
    "overlap": ("joint", ("isolated",), "mm"),
    "alternatives": ("joint", ("average",), "mm"),
    "history": ("joint", ("rod",), "mm"),
    "feedback": ("cycle", ("joint",), "unread_mm"),
    "fixed": ("cycle", strip.FIXED, "unread_mm"),
    "batch": ("cycle", ("batch",), "unread_mm"),
    "track": ("cycle", ("open",), "unread_mm"),
    "tangential": ("cycle", ("normal",), "unread_mm"),
    "update": ("open", ("legacy",), "unread_mm"),
    "shape": ("cycle", ("fixed_frame",), "unread_mm"),
    "stretch": ("cycle", ("free",), "unread_mm"),
    "selection": ("active", ("cycle", "batch", *strip.FIXED), "unread_mm"),
    "combined": ("cycle", ("baseline_cycle",), "unread_mm"),
    "target": (
        "cycle",
        ("joint", "baseline_cycle", "batch", "active", *strip.FIXED),
        "miss",
    ),
}


def audit(base, video, dest, dev):
    parent = run.inputs(base, video, dev)
    doc = read(dest / "issued.json")
    mark = doc["input"]
    if not (
        mark["development"] is dev
        and mark["methods"] == run.fingerprint()
        and mark["prior"] == digest(base / "prior.json")
        and mark["issued"] == digest(video / "issued.json")
        and sorted(parent) == sorted(doc["records"])
    ):
        raise ValueError("Wrong or incomplete forecast manifest")
    for k, r in doc["records"].items():
        if (
            read(dest / (k + ".json")) != {"input": mark, "record": r}
            or digest(dest / (k + ".npz")) != r["payload"]
            or set(r["digest"]) != set(run.ALL)
            or digest(video / k / "predictions.npz") != parent[k]["predictions"]
            or digest(video / k / "camera.npz") != parent[k]["inputs"]
        ):
            raise ValueError("Unknown submission or forecasts")
    return doc, parent


def align(ends, y, delta):
    """Use the other four grips to challenge a pure shift explanation."""
    estimate = optical.center(ends)
    reference = optical.center(y[:, :, [0, 15]])
    d = 1000 * (reference - estimate)
    remainder = d - 1000 * delta
    out = {
        "shift_mm": float(metrics.length(delta) * 1000),
        "original_mm": float(metrics.length(d).mean()),
        "aligned_mm": float(metrics.length(remainder).mean()),
        "p95_mm": float(np.quantile(metrics.length(remainder), 0.95)),
        "peak_mm": float(metrics.length(remainder).max()),
    }
    i, j = np.triu_indices(5, 1)

    def gaps(p):
        return metrics.length(p[:, i] - p[:, j])

    np.testing.assert_allclose(
        gaps(estimate + delta), gaps(estimate), rtol=0, atol=1e-12
    )
    out["pair_mm"] = float(1000 * np.abs(gaps(reference) - gaps(estimate)).mean())
    # Agreement for every possible anchor on the other four. No alternate
    # anchor is selected for a forecast, even retrospectively.
    for j in range(5):
        other = np.delete(d, j, axis=1)
        out[f"unused{j}_mm"] = float(metrics.length(other - d[0, j]).mean())
    out["unused_before_mm"] = float(metrics.length(d[:, 1:]).mean())
    v = remainder[:, 1:]
    design = np.column_stack(
        [
            np.ones(len(y) * 4),
            reference[:, 1:].reshape(-1, 2),
            np.repeat(np.linspace(0, 1, len(y)), 4),
        ]
    )
    coefficients = np.linalg.lstsq(design, v.reshape(-1, 2), rcond=None)[0]
    for i, col in enumerate(("x", "y", "time"), 1):
        out["trend_" + col] = float(metrics.length(coefficients[i]))
    length = max(1, len(y) // 4)
    for j in range(4):
        for name, x in [("early", v[:length]), ("late", v[-length:])]:
            for axis, label in enumerate("xy"):
                out[f"plug{j}_{name}_{label}_mm"] = float(x[:, j, axis].mean())
    return out


def intersections(tape, y, plane):
    # Compute only attempted rays. A logged miss has a NaN offset.
    t, j = np.nonzero(tape[:, :, 0])
    ids = j // 3
    p = tape[t, j, 1:3]
    n = tape[t, j, 3:5]
    reading = tape[t, j, 5]
    crossings = ray_audit.intersections(p[:, None], n[:, None], y[t])[:, 0]
    same = crossings[np.arange(len(t)), ids]
    count = np.isfinite(same).sum(1)
    gaps = np.abs(crossings - reading[:, None, None])
    gaps = np.where(np.isfinite(gaps), gaps, np.inf)
    own = gaps[np.arange(len(t)), ids].min(1)
    gaps[np.arange(len(t)), ids] = np.inf
    other = gaps.min((1, 2))
    pixel = np.rint(
        optical.design(p[:, None] + 0.001 * strip.OFFSETS[:, None] * n[:, None]) @ plane
    )
    clipped = ((pixel < 0) | (pixel >= [1330, 1000])).any((1, 2))
    if (clipped & np.isfinite(reading)).any():
        raise ValueError("Detector returned a value outside the field")
    return t, j, count, own, other, clipped


def crossings(tapes, y, plane):
    baseline = intersections(tapes["open"], y, plane)
    out = []
    for name, tape in tapes.items():
        t, j, count, own, other, clipped = intersections(tape, y, plane)
        hit = np.isfinite(tape[t, j, 5])
        valid = hit & (count == 1) & (own <= 10) & (other > own)
        row = {
            "method": name,
            "attempts": len(t),
            "returned": hit.sum(),
            "clipped": clipped.sum(),
            "absent": (hit & (count == 0)).sum(),
            "multiple": (hit & (count > 1)).sum(),
            "other_closer": (hit & (other < own)).sum(),
            "consistent": valid.sum(),
        }
        if np.array_equal(t, baseline[0]) and np.array_equal(j, baseline[1]):
            empty = baseline[2] == 0
            row.update(outside=empty.sum(), recovered=(empty & valid).sum())
        out.append(row)
    return out


def evaluate_all(paths, y, known):
    return {
        name: {**strip_score.response(x, y, known), **metrics.location(x[0], y[0], [])}
        for name, x in paths.items()
    }


def score(base, video, folder, dest, dev, report):
    begin = data.clock()
    if report.exists():
        raise ValueError("Choose an unused report path")
    doc, parent = audit(base, video, dest, dev)
    cal = video_run.calibration(base)
    timing = [{"record": "all", "phase": "setup", **doc["setup"]}]
    tables = {"raw": {}, "anchored": {}}
    readings = []
    fixtures = []
    for k, r in doc["records"].items():
        paths, tapes = run.unpack(dest / (k + ".npz"), r, cal[3])
        x, state = video_run.issued(video, k, parent[k])
        paths.update(baseline=x["joint"], baseline_cycle=x["seen_cycle"])
        y = data.checked_track(k, folder)
        if not (r["frames"] == len(y) == len(paths["joint"])):
            raise ValueError("Mismatched clock")
        moved, delta = field.translated(paths, y[0, 0, 0])
        known = metrics.before(y)
        for name, output in (("raw", paths), ("anchored", moved)):
            for data_path in output.values():
                if not np.isfinite(data_path).all():
                    raise ValueError("Nonfinite extension forecast")
            tables[name][k] = evaluate_all(output, y, known)
        for name in paths:
            for metric in ("delta_mm", "edge_mm", "unread_change_mm"):
                a, b = (tables[mode][k][name][metric] for mode in tables)
                if abs(a - b) > 1e-8:
                    raise ValueError("Translation changed the physical response")
        z = state["ends"]
        fixtures.append(
            {
                "record": k,
                "frames": len(y),
                "fallback": r["fallback"],
                **align(z, y, delta),
            }
        )
        for key in (0, 1):
            shifted = field.shift_map(cal[0] if key == 0 else cal[1].map, delta)
            p = z if key == 0 else paths["joint"]
            np.testing.assert_allclose(
                optical.design(p + delta) @ shifted,
                optical.design(p) @ (cal[0] if key == 0 else cal[1].map),
                rtol=0,
                atol=1e-8,
            )
        readings.extend({"record": k, **f} for f in crossings(tapes, y, cal[1].map))
        timing.extend(
            {"record": k, "phase": name, **v} for name, v in r["costs"].items()
        )
        print("Scored", k, flush=True)
    decisions = {m: decision.decide(v, dev, QUESTIONS) for m, v in tables.items()}
    rows = [
        {"record": k, "frame": m, "method": name, **entry}
        for m, v in tables.items()
        for k, c in v.items()
        for name, entry in c.items()
    ]
    means = []
    for m, v in tables.items():
        means.extend({"frame": m, **line} for line in evaluate.summary(v))
        remaining = {k: v[k] for k in v if k not in PILOT}
        if not dev:
            means.extend(
                {"frame": m, **line, "group": "outside_pilot"}
                for line in evaluate.summary(remaining)
                if line["group"] == "all"
            )
    report.mkdir(parents=True)
    timing.append({"record": "all", "phase": "score", **data.elapsed(begin)})
    for k, v in {
        "takes": rows,
        "means": means,
        "readings": readings,
        "alignment": fixtures,
        "costs": timing,
    }.items():
        evaluate.write(report / (k + ".csv"), v)
    dump(report / "comparisons.json", decisions)
    dump(
        report / "receipt.json",
        {
            "exploratory": True,
            "dev": dev,
            "pilot": list(PILOT),
            "methods": doc["input"]["methods"],
            "issued": digest(dest / "issued.json"),
            "previous": doc["input"]["issued"],
            "score": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    p = run.arguments(__doc__)
    p.add_argument("--report", type=Path, default=DEFAULT / "field-results")
    a = p.parse_args()
    if not a.report.resolve().is_relative_to(DEFAULT.resolve()):
        p.error("Choose a private output directory under work/")
    score(a.base, a.video, a.folder, a.dest, a.development, a.report)
