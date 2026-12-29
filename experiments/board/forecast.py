"""Stage-specific predictors. Only the answer stage can query a test label."""

from __future__ import annotations

import numpy as np

from benchmarks.io import digest, dump, read
from forge import lead, ribbon
from forge.optical import chord
from forge.planar import Trial

from . import data, learned, model, source, spring

ROUTES = (
    "mean",
    "median",
    "mean_fit",
    "median_fit",
    "bank",
    "pixels",
    "pixels_fit",
    "independent",
    "joint",
    "average",
)
QUERIES = ("selected", "fixed")
FIXED = (1, 8)
OTHER = ("xy_tcn", "cam_tcn", "direct")
ORDINARY = tuple(k for k in (*model.RIVALS, *model.SPECIAL) if k not in OTHER)
DETAILS = ("best_path_mm", "closest_mm", "effective", "choice", "weight")
EVIDENCE = (
    "count",
    "fallback",
    "weights",
    "scores",
    "choice",
    "support",
    "query",
    "gain",
    "bank",
)


def receipt(run, dev, previous):
    return {
        "context": digest(run / "context.json"),
        "source": {k: digest(run / (k + ".json")) for k in previous},
        "records": {},
    }


def check_previous(run, dev, stage, previous):
    doc = data.following(run, stage, dev)
    if doc["source"] != receipt(run, dev, previous)["source"]:
        raise ValueError("Previous manifest changed")
    return doc


def routes(run, dev):
    end = data.new(run, "routes")
    obs = data.following(run, "observations", dev)
    cal = data.training(obs, run, dev)
    prior = data.project(obs, run)
    meta = receipt(run, dev, ["observations"])
    for key in obs["records"]:
        view = data.field(obs, run, key, "image")
        begin = data.clock()
        candidates, features = ribbon.starts(
            prior, [p["y"] for p in cal], view["ends"], view["frame"]
        )
        cost = data.elapsed(begin)
        if set(candidates) != set(ROUTES) or set(features) != set(EVIDENCE):
            raise ValueError("Unexpected geometry output")
        # Recorded before either point measurement becomes available.
        meta["records"][key] = {
            "cost": cost,
            "candidates": data.deposit(run / "routes" / (key + ".npz"), **candidates),
            "features": data.deposit(run / "evidence" / (key + ".npz"), **features),
        }
        print("reconstructed", key, flush=True)
    dump(end, meta)


def proposals(run, geometry, key):
    row = geometry["records"][key]
    x = data.retrieve(run / "routes" / (key + ".npz"), row["candidates"], ROUTES)
    z = data.retrieve(run / "evidence" / (key + ".npz"), row["features"], EVIDENCE)
    picked = ribbon.suggestion(z["bank"], z["weights"])[:2]
    if not np.array_equal(picked, z["query"]):
        raise ValueError("Point selection inconsistent with issued candidates")
    return x, z


def sites(z):
    return {"selected": tuple(z["query"].tolist()), "fixed": FIXED}


def answer(run, dev, folder):
    """The assessor simulates two mutually exclusive single-point experiments."""
    end = data.new(run, "answers")
    geometry = check_previous(run, dev, "routes", ["observations"])
    meta = receipt(run, dev, ["routes"])
    for key in geometry["records"]:
        _, z = proposals(run, geometry, key)
        y = data.checked_track(key, folder)
        out = {}
        for how, (i, j) in sites(z).items():
            # Different files. A method can receive its own point only.
            out[how] = data.deposit(
                run / "answers" / how / (key + ".npz"), point=y[0, i, j]
            )
        meta["records"][key] = out
    dump(end, meta)


def updated(z, run, answers, key, how):
    ans = data.retrieve(
        run / "answers" / how / (key + ".npz"), answers["records"][key][how], ("point",)
    )
    return ribbon.inspect_pose(z["bank"], z["weights"], (*sites(z)[how], ans["point"]))


def propagate(pose, ends, q, records):
    # No measured second interior pose is available here. Carry the
    # reconstruction between the first two endpoint frames.
    a = chord(ends[:2])
    seed = pose[None] + (a - a[0])
    seed[:, :, [0, -1]] = ends[:2]
    return lead.predict(model.camera_trial(seed, ends, q), records)


def blind(start, ends):
    return Trial(start, ends, np.zeros(ends.shape[:3]))


def bounded(t, p, methods):
    if sorted(p) != sorted(methods):
        raise ValueError(f"Missing or unexpected forecast: {set(methods) ^ set(p)}")
    for name, y in p.items():
        if (
            y.shape != (len(t.ends), 4, 16, 2)
            or not np.array_equal(y[:2], t.start)
            or not np.allclose(y[:, :, [0, -1]], t.ends, rtol=0, atol=1.0e-10)
        ):
            raise ValueError(f"Initialization or endpoint mismatch in {name}")


def prefix(full, short, tol=1.0e-9):
    if sorted(full) != sorted(short):
        raise ValueError("Different model sets")
    for name, pred in short.items():
        if not np.allclose(
            full[name][: len(pred)], pred, atol=tol, rtol=0, equal_nan=True
        ):
            raise ValueError(f"Prefix changed in {name}")


def xy_forecast(t, fit, setting):
    if np.any(t.angle):
        raise ValueError("Unexpected turns")
    out, diag = fit.emit(t)
    out.update(model.simple(t, setting))
    return out, diag


def optical(start, ends, q, fit):
    t = model.camera_trial(start, ends, q)
    out, diag = fit.emit(t)
    # Zero-latency has additional information. Kept outside all decision
    # families. Only the query is shifted, not the archive.
    for delay, tag in ((0, "fresh"), (4, "late")):
        out[f"cam_paired_{tag}"] = lead.predict(
            model.camera_trial(start, ends, q, delay), fit.records
        )
    return out, diag


def one(key, run, obs, geometry, answers, settings, xy, cam, verify):
    costs = {}
    row = {}
    candidates, z = proposals(run, geometry, key)
    begin = data.clock()
    for name in QUERIES:
        candidates[name] = updated(z, run, answers, key, name)
    ends = data.field(obs, run, key, "driver")["ends"]
    # This stage operates on proposals and driver readings alone.
    q = data.field(obs, run, key, "turns")["turns"]
    recovered = {k: propagate(p, ends, q, cam.records) for k, p in candidates.items()}
    costs["image_motion"] = data.elapsed(begin)
    row["image"] = data.deposit(run / "image" / (key + ".npz"), **recovered)
    # Start a fresh tracked-start evaluation. Driver-only predictors
    # receive a zero-valued angle tape. No image or geometry inputs.
    start = data.field(obs, run, key, "start")["start"]
    t = blind(start, ends)
    begin = data.clock()
    plain, d = xy_forecast(t, xy, settings)
    costs["plain"] = data.elapsed(begin)
    begin = data.clock()
    opt, v = optical(start, ends, q, cam)
    costs["camera"] = data.elapsed(begin)
    begin = data.clock()
    individual = lead.predict(model.camera_trial(start, ends, q), cam.records)
    costs["candidate_replay"] = data.elapsed(begin)
    np.testing.assert_allclose(individual, opt[model.PRIMARY], atol=1.0e-11, rtol=0.0)
    x = {**plain, **opt}
    bounded(t, x, ORDINARY)
    if verify:
        begin = data.clock()
        n = min(34, len(ends) - 1)
        prefix(plain, xy_forecast(blind(start, ends[:n]), xy, settings)[0])
        prefix(opt, optical(start, ends[:n], q[:n], cam)[0])
        prefix(
            recovered,
            {
                k: propagate(p, ends[:n], q[:n], cam.records)
                for k, p in candidates.items()
            },
        )
        costs["prefix"] = data.elapsed(begin)
    row["ordinary"] = data.deposit(run / "ordinary" / (key + ".npz"), **x)
    for code, u in [("xy", d), ("cam", v)]:
        row[code] = data.deposit(run / code / (key + ".npz"), **u)
    row["costs"] = costs
    return row


def predict(run, dev):
    end = data.new(run, "predictions")
    obs = data.following(run, "observations", dev)
    geometry = check_previous(run, dev, "routes", ["observations"])
    answers = check_previous(run, dev, "answers", ["routes"])
    meta = receipt(run, dev, ["observations", "routes", "answers"])
    begin = data.clock()
    archive = model.memories(data.training(obs, run, dev))
    meta["build"] = data.elapsed(begin)
    begin = data.clock()
    settings, index, errors = spring.fit(
        [model.off(r.trial) for r in archive], [r.y for r in archive]
    )
    meta["springs"] = {"indices": index, "mm": errors, "cost": data.elapsed(begin)}
    xy, meta["plain"] = model.Model.calibrate(archive, False)
    cam, meta["optical"] = model.Model.calibrate(archive, True)
    meta["parameters"] = {"xy": xy.physical.rows, "cam": cam.physical.rows}
    print("calibrated", flush=True)
    for key in obs["records"]:
        meta["records"][key] = one(
            key, run, obs, geometry, answers, settings, xy, cam, True
        )
        print("forecast", key, flush=True)
    dump(end, meta)


def reference(run, dev, folder=source.ROOT):
    """Isolated PyTorch CPU process, with no fitting on development or test."""
    import torch

    torch.set_num_threads(1)
    end = data.new(run, "references")
    obs = data.following(run, "observations", dev)
    first = check_previous(
        run, dev, "predictions", ["observations", "routes", "answers"]
    )
    meta = receipt(run, dev, ["observations", "predictions"])
    # Use only the setting indices fixed on calibration.
    settings = spring.grid()[first["springs"]["indices"]]
    code = spring.upstream(folder)
    archive = model.memories(data.training(obs, run, dev))
    meta["torch"] = str(torch.__version__)
    meta["neural"] = {}
    nets = {}
    for tag in ("xy_tcn", "cam_tcn"):
        begin = data.clock()
        nets[tag], info = learned.neural(archive, tag == "cam_tcn")
        meta["neural"][tag] = {**info, "cost": data.elapsed(begin)}
        print("trained", tag, flush=True)
    for key in obs["records"]:
        start = data.field(obs, run, key, "start")["start"]
        ends = data.field(obs, run, key, "driver")["ends"]
        t = blind(start, ends)
        q = data.field(obs, run, key, "turns")["turns"]
        tt = model.camera_trial(start, ends, q)
        begin = data.clock()
        out = {"xy_tcn": nets["xy_tcn"](t), "cam_tcn": nets["cam_tcn"](tt)}
        clock = data.elapsed(begin)
        prior = run / "references" / (key + ".json")
        context = {"sources": meta["source"], "torch": meta["torch"], "key": key}
        if prior.exists():
            row = read(prior)
            if row["context"] != context:
                raise ValueError("Changed reference inputs")
            saved = data.retrieve(
                prior.with_suffix(".npz"), row["record"]["payload"], OTHER
            )
            bounded(t, saved, OTHER)
            for method, value in out.items():
                np.testing.assert_array_equal(value, saved[method])
            meta["records"][key] = row["record"]
            print("verified reference", key, flush=True)
            continue
        begin = data.clock()
        out["direct"] = spring.direct(t, settings, code)
        reference_cost = data.elapsed(begin)
        bounded(t, out, OTHER)
        begin = data.clock()
        n = min(12, len(ends) - 1)
        st = blind(start, ends[:n])
        prefix(
            out,
            {
                "xy_tcn": nets["xy_tcn"](st),
                "cam_tcn": nets["cam_tcn"](model.camera_trial(start, ends[:n], q[:n])),
                "direct": spring.direct(st, settings, code),
            },
            tol=1.0e-5,
        )
        meta["records"][key] = {
            "prefix": data.elapsed(begin),
            "network": clock,
            "direct": reference_cost,
            "payload": data.deposit(run / "references" / (key + ".npz"), **out),
        }
        dump(prior, {"context": context, "record": meta["records"][key]})
        print("reference", key, flush=True)
    dump(end, meta)


def manifests(run, dev):
    obs = data.following(run, "observations", dev)
    routes = check_previous(run, dev, "routes", ["observations"])
    answer = check_previous(run, dev, "answers", ["routes"])
    fit = check_previous(run, dev, "predictions", ["observations", "routes", "answers"])
    ref = check_previous(run, dev, "references", ["observations", "predictions"])
    return obs, routes, answer, fit, ref


def products(run, key, documents):
    obs, geometry, answers, fit, ref = documents
    row = fit["records"][key]
    p = data.retrieve(run / "ordinary" / (key + ".npz"), row["ordinary"], ORDINARY)
    p.update(
        data.retrieve(
            run / "references" / (key + ".npz"), ref["records"][key]["payload"], OTHER
        )
    )
    d = {
        k: data.retrieve(run / k / (key + ".npz"), row[k], DETAILS)
        for k in ("xy", "cam")
    }
    r = data.retrieve(run / "image" / (key + ".npz"), row["image"], (*ROUTES, *QUERIES))
    prior, support = proposals(run, geometry, key)
    for name in QUERIES:
        prior[name] = updated(support, run, answers, key, name)
    t = blind(
        data.field(obs, run, key, "start")["start"],
        data.field(obs, run, key, "driver")["ends"],
    )
    bounded(t, p, (*model.RIVALS, *model.SPECIAL))
    for name, pred in r.items():
        if not np.allclose(pred[0], prior[name], rtol=0, atol=1.0e-10):
            raise ValueError("Issued reconstruction changed")
    return p, r, d, support
