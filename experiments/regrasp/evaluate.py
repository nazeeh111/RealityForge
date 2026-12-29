"""Rebuild the observation boundary and score only sealed forecasts."""

from __future__ import annotations

import csv

import numpy as np

from benchmarks.audit import windows
from benchmarks.io import digest, dump, read
from benchmarks.metrics import mean_mm, norm, score
from benchmarks.split import load
from forge.equilibrium import Settings, solve, uncertainty
from forge.partial import Paired
from forge.sources import DEFAULT, acquire
from forge.world import edges

from . import camera, data, decision, forecast, models
from .roster import LOCK, NAMES, ROSTER, inventory, split, verify


def groups(t):
    a, b, c = t.fixed
    free = t.free
    if not a or b + 1 != c:
        raise ValueError("Expected a middle grasp")
    downstream = free[free > a + 1]
    u, v = edges(t.chains).T
    keep = np.isin(u, downstream) & np.isin(v, downstream)
    tips = [chain[-1] for chain in t.chains[1:]]
    if not keep.any() or len(tips) != 2 or not set(tips) <= set(downstream):
        raise ValueError("Unexpected downstream topology")
    return downstream, tips, u[keep], v[keep]


def metrics(t, x, y):
    downstream, tips, u, v = groups(t)
    a, _b, c = t.fixed
    hidden = models.masked_index(t)
    prior = score(t, x, y)
    e = x[2:] - y[2:]
    d = e[:, downstream]
    spans = norm(np.diff(x[2:, a : c + 1], axis=1))
    initial = norm(np.diff(y[1, a : c + 1], axis=0))
    if initial.min() <= 0:
        raise ValueError("Zero-length measured span")
    return {
        "down_mm": mean_mm(d),
        "mm": prior["mm"],
        "tips_mm": mean_mm(e[:, tips]),
        "tail_mm": mean_mm(e[:, :a]),
        "down_response_mm": mean_mm(d[10:] - d[:-10]),
        "response_mm": prior["response_mm"],
        "down_edge_mm": mean_mm(e[:, v] - e[:, u]),
        "edge_mm": prior["edge_mm"],
        "length_mm": prior["length_mm"],
        "boundary_deg": prior["boundary_deg"],
        "early_mm": mean_mm(d[:100]),
        "late_mm": mean_mm(d[-100:]),
        "worst_mm": prior["worst_mm"],
        "max_stretch": float(np.abs(spans / initial - 1.0).max()),
        "trigger_mm": prior["trigger_mm"],
        "online_mm": prior["online_mm"],
        "imputation_mm": mean_mm(x[:2, hidden] - y[:2, hidden]),
        "hidden_mm": mean_mm(e[:, hidden]),
    }


def twist_oracle(t, x, y, angle):
    """Best error on each tip if we knew its true target and could roll
    that rigid arm independently, leaving its root and the trunk fixed.
    """
    errors = []
    for root, *arm in t.chains[1:]:
        tangent = x[2:, root + 1] - x[2:, root - 1]
        w = tangent / norm(tangent)[:, None]
        a = x[2:, arm[-1]] - x[2:, root]
        b = y[2:, arm[-1]] - x[2:, root]
        axial = (a * w).sum(1)[:, None] * w
        r = a - axial
        s = np.cross(w, r)
        relative = np.arctan2((s * b).sum(1), (r * b).sum(1))
        phi = np.clip(relative, -angle, angle)[:, None]
        errors.append(norm(axial + r * np.cos(phi) + s * np.sin(phi) - b))
    return float(np.mean(errors) * 1000)


def diagnostic(t, payload, y, visible):
    x = payload[models.PRIMARY]
    trace = payload["trace"]
    expected, verification = solve(t)
    np.testing.assert_allclose(x, expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(trace, verification, atol=1e-10, rtol=0)
    _, tips, _, _ = groups(t)
    radius = uncertainty(t, x, models.ANGLE)
    for sign, key in ((-1, "twist_minus"), (1, "twist_plus")):
        if key in payload:
            theta = sign * models.ANGLE
            signed = solve(t, Settings(roll_left=theta, roll_right=theta))[0]
            np.testing.assert_allclose(payload[key], signed, atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                norm(payload[key] - x), radius, atol=1e-9, rtol=0
            )
    j = models.masked_index(t)
    e = (y[:2, j] - visible["mean"]).ravel()
    c = visible["covariance"]
    a, b, last = t.fixed
    ref = norm(np.diff(y[1, a : last + 1], axis=0))
    strain = norm(np.diff(y[2:, a : last + 1], axis=1)) / ref - 1
    err = norm(x[2:, tips] - y[2:, tips])
    wraps = np.flatnonzero(np.abs(np.diff(trace[2:, 4])) > np.pi) + 3
    worst = -1
    driver_at_worst = 0.0
    if len(wraps):
        peak = norm((x[wraps] - x[wraps - 1])[:, tips]).max(1)
        worst = int(wraps[np.argmax(peak)])
        driver_at_worst = float(
            1000 * norm(x[worst, t.fixed] - x[worst - 1, t.fixed]).max()
        )
    fraction = norm(np.diff(x[2:, a : last + 1], axis=1)) / ref - 1
    return {
        "measured_free_peak_strain": float(np.abs(strain[:, :-1]).max()),
        "free_peak_strain": float(np.abs(fraction[:, :-1]).max()),
        "imposed_peak_strain": float(np.abs(strain[:, -1]).max()),
        "wrap_largest_tip_step_frame": worst,
        "pin_step_at_largest_tip_wrap_mm": driver_at_worst,
        "wrap_max_tip_step_mm": float(
            1000 * norm((x[wraps] - x[wraps - 1])[:, tips]).max(initial=0.0)
        ),
        "wrap_max_pin_step_mm": float(
            1000 * norm((x[wraps] - x[wraps - 1])[:, t.fixed]).max(initial=0.0)
        ),
        "measured_peak_strain": float(np.abs(strain).max()),
        "response_peak_strain": float(trace[:, 3].max()),
        "max_driver_mm": float(norm(y[2:, a] - y[1, a]).max() * 1000),
        "max_terminal_mm": float(norm(y[2:, [b, last]] - y[1, [b, last]]).max() * 1000),
        "max_last_update_mm": float(1000 * trace[:, 2].max()),
        "max_rise": float(trace[:, 5].max()),
        "max_closure_deg": float(np.rad2deg(np.max(np.abs(trace[:, 4])))),
        "wraps": int((np.abs(np.diff(trace[2:, 4])) > np.pi).sum()),
        "mean_radius_mm": float(1000 * radius[2:, tips].mean()),
        "outside": float((err > radius[2:, tips] + 1e-9).mean()),
        "perfect_roll_mm": twist_oracle(t, x, y, np.pi),
        "bounded_roll_mm": twist_oracle(t, x, y, models.ANGLE),
        "pair_d2": float(e @ np.linalg.solve(c, e)),
        "pair_trace_mm2": float(np.trace(c) * 1e6),
        "nominal_reduction_mm2": float(visible["reduction"] * 1e6),
        "visible_distance": float(visible["distance"]),
    }


def audit_fit(folder, meta, entry, fitting):
    ts, ys = data.fit_set(folder, meta, entry)
    if entry["training"] != [v.digest() for v in fitting] or any(
        not np.array_equal(v.read(), y) for v, y in zip(fitting, ys, strict=True)
    ):
        raise ValueError("Calibration content or order changed")
    return Paired.fit(ts, ys)


def audit_one(folder, meta, row, prior, t, y):
    concealed, values = data.measure(prior, t)
    for phase, real in [("visible", concealed), ("full", t)]:
        stored = data.inputs(folder, meta, row, phase)
        for field in ("start", "driver", "observed"):
            np.testing.assert_array_equal(getattr(stored, field), getattr(real, field))
    for phase, value in zip(models.SCALAR, values, strict=True):
        np.testing.assert_allclose(
            data.observation(folder, row, phase), value[0], atol=1e-10, rtol=0
        )
    raw = data.fetch(folder / "outcomes" / (row["key"] + ".npz"), row["truth"], ["y"])
    np.testing.assert_array_equal(y, raw["y"])
    return concealed


def packets(folder, row, t, hidden, seals):
    extra = {
        "visible": ["mean", "covariance", "axis", "reduction", "distance"],
        "full": ["trace", "camera"],
    }
    key = row["key"]
    out, failed, aux = {}, {}, {}
    for phase, methods in forecast.phases().items():
        seal = seals[phase]
        errors = seal["failed"].get(key, {})
        valid = [m for m in methods if m not in errors]
        values = data.fetch(
            folder / "predictions" / phase / (key + ".npz"),
            seal["files"][key],
            [*valid, *extra.get(phase, [])],
        )
        aux[phase] = {k: values.pop(k) for k in extra.get(phase, [])}
        v = t if phase in ("neural", "full") else hidden
        if forecast.validate(v, values, valid):
            raise ValueError("Failure was not declared")
        out.update(values)
        failed.update(errors)
    if set(out) & set(failed) or (set(out) | set(failed)) != set(models.methods()):
        raise ValueError("Incomplete or duplicate forecast")
    return out, failed, aux


def dump_csv(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def recheck_source(src, row, earlier, seen):
    if row["label"] != src.label or row["recording"] != src.digest():
        raise ValueError("Changed source")
    try:
        t, y = load(src)
    except (ValueError, TypeError, OverflowError):
        if row.get("failure") != "decode":
            raise
        return None
    codes = windows(y)
    if row["shared_earlier"] != len(codes & earlier) or row["shared_target"] != len(
        codes & seen
    ):
        raise ValueError("Changed source window audit")
    seen.update(codes)
    if codes & earlier:
        if row.get("failure") != "embargo overlap":
            raise ValueError("Unreported embargo overlap")
        return None
    if "failure" in row:
        raise ValueError("Omitted a valid clip")
    return t, y


def score_object(folder, name, meta, entry, seals, root):
    fitting, embargo, cases = split(name, root)
    prior = audit_fit(folder, meta, entry, fitting)
    previous = data.past(name, root, fitting, embargo)
    earlier = set().union(*(windows(v.read()) for v in previous))
    seen = set()
    rows, details, plans = [], [], []
    penalty = {k: decision.PENALTY for k in decision.DISTANCES}
    for src, row, group in zip(cases, entry["clips"], meta["groups"], strict=True):
        base = {"object": name, "clip": row["key"], "group": group}
        check = recheck_source(src, row, earlier, seen)
        if check is None:
            rows.extend(
                {**base, "method": method, "failure": row["failure"], **penalty}
                for method in models.methods()
            )
            plans.extend(camera.costs(base, None, None, None, None))
            continue
        t, y = check
        hidden = audit_one(folder, meta, row, prior, t, y)
        out, failed, aux = packets(folder, row, t, hidden, seals)
        p = prior.condition(hidden)
        initial = aux["visible"]
        np.testing.assert_allclose(initial["mean"], p.mean, atol=1e-10, rtol=0)
        np.testing.assert_allclose(initial["covariance"], p.cov, atol=1e-10, rtol=0)
        np.testing.assert_allclose(initial["axis"], p.proposal()[0], atol=1e-8, rtol=0)
        for method in models.methods():
            fail = failed.get(method, "")
            stats = penalty if fail else metrics(t, out[method], y)
            rows.append({**base, "method": method, "failure": fail, **stats})
        plans.extend(
            camera.costs(base, t, out.get(models.PRIMARY), aux["full"]["camera"], y)
        )
        if models.PRIMARY in out:
            audit = diagnostic(t, {**out, **aux["full"]}, y, initial)
            details.append({**base, **audit})
    return rows, details, plans


def score_all(report, run=data.RUN, root=DEFAULT):
    if report.exists() and any(report.iterdir()):
        raise ValueError("Use an empty directory for results")
    roster = verify()
    entries = data.manifest(run)
    # Check all expected prediction hashes across both objects before
    # opening even the first reference track.
    standard = forecast.verify_pass(run, False)
    neural = forecast.verify_pass(run, True)
    begin = data.clock()
    acquire(root, ("DEFT",))
    if inventory(root) != read(ROSTER):
        raise ValueError("Source inventory changed")
    rows, details, plans = [], [], []
    audit = {
        "lock": digest(LOCK),
        "objects": {},
        "passes": {s: read(run / (s + ".json")) for s in ("nonneural", "neural")},
    }
    for name in NAMES:
        packs = {**standard[name], **neural[name]}
        records, stats, schedules = score_object(
            run / name, name, roster[name], entries[name], packs, root
        )
        rows.extend(records)
        details.extend(stats)
        plans.extend(schedules)
        audit["objects"][name] = {
            "preparation": entries[name],
            "phases": {
                k: {field: v for field, v in packet.items() if field != "details"}
                for k, packet in packs.items()
            },
            "tcn": packs["neural"]["details"],
            "seals": {
                k: digest(run / name / "predictions" / k / "seal.json") for k in packs
            },
        }
        print(name, len(records), "scored", flush=True)
    summary, verdict = decision.evaluate(rows, roster)
    planner = camera.compare(plans, roster)
    audit["score"] = data.cost(begin)
    dump_csv(report / "camera.csv", plans)
    dump(report / "camera.json", planner)
    dump_csv(report / "scores.csv", rows)
    dump_csv(report / "means.csv", summary)
    if details:
        dump_csv(report / "diagnostics.csv", details)
    dump(report / "decision.json", verdict)
    dump(report / "receipt.json", audit)
    for key, v in verdict.items():
        print(key, v["best"], v["gain_mm"], v["passed"], flush=True)
