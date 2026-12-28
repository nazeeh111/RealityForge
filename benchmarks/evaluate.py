"""Sealed forecast evaluation. Does not import or train upstream models."""

import csv
import json
import numpy as np
from .io import read, digest, dump, inputs, roster
from .metrics import decision, score, failure, summarize
from .predict import DEFAULT_METHODS, PRIMARY, RIVALS
from forge.sources import TEST

METRICS = (
    "mm",
    "rmse_mm",
    "tip_mm",
    "edge_mm",
    "length_mm",
    "response_mm",
    "boundary_deg",
    "first_mm",
    "late_mm",
    "p95_mm",
    "worst_mm",
    "trigger_mm",
    "online_mm",
    "clearance_mm",
    "breach_error",
    "missed_breach",
    "false_alarm",
    "radius_mm",
    "coverage",
    "xz_iou",
    "initial_missing_mm",
)


def committed(folder, index, quick=False):
    meta = read(folder / "predictions.json")
    expected = [c["id"] for c in index["clips"] if not c.get("failure")]
    if quick:
        expected = expected[:1]
    if (
        meta["object"] != index["object"]
        or set(meta["files"]) != set(expected)
        or bool(meta.get("quick")) != quick
    ):
        raise ValueError("Incomplete or mismatched forecast collection")
    for key, checksum in meta["files"].items():
        if digest(folder / (key + ".npz")) != checksum:
            raise ValueError(f"Changed prediction {key}")
    return meta


def evaluate(run, name, parts, quick=False):
    # Verify all committed predictions before loading any outcomes.
    index = read(run / "input" / name / "index.json")
    folders = {part: run / part / name for part in parts}
    receipts = {p: committed(f, index, quick) for p, f in folders.items()}
    probes = dict((i["id"], t) for i, t in inputs(run / "input" / name)[2])
    refs = read(run / "outcome" / name / "sources.json")
    if any(r["fit"] for r in refs["windows"]):
        raise ValueError("Overlapping records in sealed outcome manifest")
    methods = (PRIMARY,) if quick else DEFAULT_METHODS
    if "neural" in parts:
        methods += ("tcn",)
    if "reference" in parts:
        methods += ("deft",)
    rows = []
    for item, ref in zip(index["clips"], refs["targets"], strict=True):
        key = item["id"]
        if key != ref["id"]:
            raise ValueError("Unpaired target")
        if quick and key != "000":
            continue
        base = dict(object=name, grip=item["grip"], clip=key)
        if item.get("failure"):
            rows.extend(
                dict(**base, method=m, **failure(item["failure"])) for m in methods
            )
            continue
        path = run / "outcome" / name / (key + ".npz")
        if digest(path) != ref["response"]:
            raise ValueError("Changed outcome")
        with np.load(path, allow_pickle=False) as z:
            y = z["y"]
        t = probes[key]
        if not np.array_equal(t.start, y[:2]) or not np.array_equal(
            t.driver[:, t.fixed, 1:], y[:, t.fixed]
        ):
            raise ValueError("Target does not match initial state and action")
        predictions = {}
        for folder in folders.values():
            with np.load(folder / (key + ".npz"), allow_pickle=False) as z:
                predictions.update({m: z[m] for m in z.files})
        for method in methods:
            try:
                if method not in predictions:
                    raise ValueError("Forecast missing at seal")
                x = predictions[method]
                vals = score(
                    t, x, y, visual=method in (PRIMARY, "fixed_hybrid", "tcn", "deft")
                )
                vals["breach_error"] = abs(vals["alarm"] - vals["breach"])
                vals["missed_breach"] = (
                    int(not vals["alarm"]) if vals["breach"] else None
                )
                vals["false_alarm"] = vals["alarm"] if not vals["breach"] else None
                if method.endswith("_mean"):
                    rad = predictions[method[:-5] + "_radius"][2:, t.free]
                    err = np.linalg.norm((x - y)[2:, t.free], axis=-1)
                    vals["radius_mm"] = float(1000 * rad.mean())
                    vals["coverage"] = float((err <= rad).mean())
                if method in ("chord", "prior"):
                    i = t.chains[0][len(t.chains[0]) // 2]
                    vals["initial_missing_mm"] = float(
                        1000 * np.linalg.norm(x[:2, i] - y[:2, i], axis=-1).mean()
                    )
            except (ValueError, FloatingPointError) as e:
                vals = failure(e)
            rows.append(
                dict(
                    **base,
                    method=method,
                    **{k: v for k, v in vals.items() if v is not None},
                )
            )
    return rows, receipts


def csv_file(path, rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: format(v, ".10g") if isinstance(v, float) else v for k, v in r.items()}
            for r in rows
        )


def tables(rows):
    objects, summary = [], []
    for grip in ("ends", "middle"):
        for method in sorted({r["method"] for r in rows}):
            subset = [r for r in rows if r["grip"] == grip and r["method"] == method]
            if not subset:
                continue
            names = sorted({r["object"] for r in subset})
            total = dict(
                grip=grip,
                method=method,
                objects=len(names),
                sequences=len(subset),
                failures=sum("failure" in r for r in subset),
            )
            for name in names:
                sample = [r for r in subset if r["object"] == name]
                row = dict(
                    grip=grip,
                    method=method,
                    object=name,
                    sequences=len(sample),
                    failures=sum("failure" in r for r in sample),
                )
                for key in METRICS:
                    v = [r[key] for r in sample if key in r]
                    if v:
                        row[key] = float(np.mean(v))
                    row[key + "_n"] = len(v)
                objects.append(row)
            for key in METRICS:
                v = summarize(subset, key, names)
                valid = v[np.isfinite(v)]
                if len(valid):
                    total[key] = float(valid.mean())
                total[key + "_objects"] = len(valid)
            summary.append(total)
    return objects, summary


def report(rows, output, official=False):
    output.mkdir(parents=True, exist_ok=True)
    objects, summary = tables(rows)
    csv_file(output / "sequences.csv", rows)
    csv_file(output / "objects.csv", objects)
    csv_file(output / "averages.csv", summary)
    selected = [r for r in rows if r["method"] == PRIMARY]
    worst = sorted(selected, key=lambda r: -r["mm"])[:8]
    dump(output / "tails.json", worst)
    if official:
        planned = roster()
        pairs = [
            (o, f"{i:03d}", "middle" if "_mid_clamp/" in clip else "ends")
            for o in TEST
            for i, clip in enumerate(planned[o]["targets"])
        ]
        for m in (*DEFAULT_METHODS, "tcn"):
            if sorted(pairs) != sorted(
                (r["object"], r["clip"], r["grip"]) for r in rows if r["method"] == m
            ):
                raise ValueError("Unexpected or missing test rows for " + m)
        gate = decision(
            rows, TEST, PRIMARY, RIVALS, [(o, i) for o, i, g in pairs if g == "ends"]
        )
        dump(output / "decision.json", gate)
        print(json.dumps(gate, indent=1))
    for r in summary:
        print(
            f"{r['grip']:7s} {r['method']:19s} n={r['sequences']:3d} mean={r['mm']:7.2f} mm, "
            f"trigger={r['trigger_mm']:6.2f} mm, failures={r['failures']}"
        )
