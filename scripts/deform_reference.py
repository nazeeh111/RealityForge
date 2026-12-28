"""Exploratory, post-commit DEFORM physics replay and calibration comparison.

No trained DEFORM weights are supplied by the authors at this revision.
Use the published object-specific physical initializer and solver, zero the
random neural readout, and optionally fit our prespecified ridge correction.
This does not implement the paper's long neural training run.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from argparse import ArgumentParser
from pathlib import Path
from types import ModuleType

import numpy as np

from benchmarks.io import digest, dump, inputs, read, save
from benchmarks.metrics import failure, score
from forge.engine import Timer
from forge.identify import Calibration
from forge.learn import train
from forge.projection import project
from forge.sources import DEFAULT, REVS

# These are the upstream Git blob IDs, independent of user Git configuration.
BLOBS = {
    "DEFORM_func.py": "e7f7a6d9d2d6b52ed14f7fedd958f21c5b0fc839",
    "DEFORM_sim.py": "f221c7ea18cf1bcf4351f7dc01f03cbcc8c41f56",
    "util.py": "9786ec3964ec5437f5d57b217bbe8d38e7c20ba2",
    "train_DEFORM.py": "e06280594555d3b3baa7e6bc7f81ca5651d87da3",
}


def upstream(repo):
    data = {}
    for name, sha in BLOBS.items():
        path = repo / name
        if path.is_symlink():
            raise ValueError("Refusing symlink")
        buf = path.read_bytes()
        if (
            hashlib.sha1(b"blob " + str(len(buf)).encode() + b"\0" + buf).hexdigest()
            != sha
        ):
            raise ValueError("Changed DEFORM source " + name)
        data[name] = buf.decode()
    return data


def setup(repo, name):
    """Execute only verified code and the object initializer. No data loaders."""
    import torch

    if name not in ("DLO1", "DLO2", "DLO3", "DLO4", "DLO5"):
        raise ValueError("Unknown DLO")
    code = upstream(repo)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(724)
    # PyG 2.4 imports process-affinity helpers at import time on all platforms.
    # No affinity helpers or loaders are used here.
    if importlib.util.find_spec("psutil") is None:
        empty = ModuleType("psutil")
        empty.__spec__ = importlib.util.spec_from_loader("psutil", None)
        sys.modules["psutil"] = empty
    # The dense rod optimizer never invokes the optional URDF features.
    try:
        from torchkin import Robot  # noqa: F401 - check availability of optional API
    except ImportError:

        def unavailable(*args, **kwargs):
            raise RuntimeError("URDF kinematics are not available")

        kin = ModuleType("torchkin")
        kin.__spec__ = importlib.util.spec_from_loader("torchkin", None)
        kin.Robot = kin.get_forward_kinematics_fns = unavailable
        sys.modules["torchkin"] = kin
    import theseus
    import torch_geometric

    mods = {}
    for mod in ("util", "DEFORM_func", "DEFORM_sim"):
        file = mod + ".py"
        m = ModuleType(mod)
        m.__file__ = str(repo / file)
        sys.modules[mod] = m
        exec(compile(code[file], m.__file__, "exec"), vars(m))  # noqa: S102 - verified upstream blob
        mods[mod] = m
    lines = code["train_DEFORM.py"].splitlines(keepends=True)
    if (
        'DLO_type == "DLO1"' not in lines[135]
        or "clamped_index[clamped_selection]" not in lines[330]
    ):
        raise ValueError("Initializer bounds")
    fn = (
        "def make(DLO_type,DEFORM_func,DEFORM_sim,device):\n"
        + "".join(lines[135:331])
        + "    return DEFORM_func,DEFORM_sim,clamped_selection,clamped_index\n"
    )
    env = {
        "torch": torch,
        "nn": torch.nn,
        "computeEdges": mods["util"].computeEdges,
        "computeLengths": mods["util"].computeLengths,
    }
    exec(compile(fn, str(repo / "train_DEFORM.py"), "exec"), env)  # noqa: S102 - pinned initializer only
    f, m, idx, mask = env["make"](
        name, mods["DEFORM_func"].DEFORM_func, mods["DEFORM_sim"].DEFORM_sim, "cpu"
    )
    m.eval()
    with torch.no_grad():
        m.fc[-1].weight.zero_()
        m.fc[-1].bias.zero_()
    print(
        name,
        "torch",
        torch.__version__,
        "PyG",
        torch_geometric.__version__,
        "Theseus",
        getattr(theseus, "__version__", "unknown"),
        flush=True,
    )
    return f, m, idx, mask


def rollout(engine, ts, steps=None):
    """Follow the torch evaluation branch using only incoming imposed points."""
    import torch

    f, m, idx, mask = engine
    size = len(ts)
    n = m.n_vert
    if any(
        t.fixed != [0, 1, n - 2, n - 1]
        or t.dt != 0.01
        or not np.all(t.driver[:, :, 0] == t.driver[0, :, 0])
        for t in ts
    ):
        raise ValueError("Mismatch in DEFORM boundary layout")
    starts = np.stack([t.start for t in ts])
    u = np.stack([t.driver[2:][:, t.fixed, 1:] for t in ts])
    steps = len(u[0]) if steps is None else steps
    if not 1 <= steps <= len(u[0]):
        raise ValueError("Invalid horizon")
    path = np.empty((size, steps + 2, n, 3))
    path[:, :2] = starts
    with torch.no_grad():
        start = torch.tensor(starts, dtype=torch.float32)
        boundary = torch.tensor(u, dtype=torch.float32)
        basis = torch.tensor([[0.0, 0.6, 0.8], [0.0, 0.0, 1.0]]).repeat(size, 1, 1)
        x = start[:, 1].clone()
        prev = start[:, 0].clone()
        v = (x - prev) / 0.01
        axis = f.compute_u0(x[:, 1] - x[:, 0], basis[:, 0])
        theta = torch.zeros(size, n - 1)
        m.m_restWprev, m.m_restWnext, m.learned_pmass = m.Rod_Init(
            size, basis, m.m_restEdgeL.repeat(size, 1), mask
        )
        for j in range(steps):
            if j > 0:
                axis = f.parallelTransportFrame(
                    prev[:, 1] - prev[:, 0], x[:, 1] - x[:, 0], axis
                )
            prev = x.clone()
            x, v, theta = m(
                x, v, basis, mask, axis, boundary[:, j], idx, theta, mode="evaluation"
            )
            path[:, j + 2] = x.numpy()
            if (j + 1) % 100 == 0:
                print(size, "batch", j + 1, flush=True)
    if not np.isfinite(path).all():
        raise ValueError("Nonfinite DEFORM rollout")
    return path


def state(pred):
    return pred, pred[None]


def stage(run, repo, name):
    src = run / "input" / name
    dest = run / "deform" / name
    index = digest(src / "index.json")
    if (dest / "receipt.json").exists():
        info = read(dest / "receipt.json")
        if (
            info["code"] != digest(Path(__file__))
            or info["index"] != index
            or any(
                digest(dest / (key + ".npz")) != sha
                for key, sha in info["files"].items()
            )
        ):
            raise ValueError("Changed DEFORM forecast")
        print(name, "Verified existing forecast")
        return
    trials, y, probes = inputs(src)
    timer = Timer()
    timer.start()
    engine = setup(repo, name)
    timer.stop("initialize")

    def batch(key, programs):
        path = dest / (key + ".npz")
        rec = dest / (key + ".json")
        if rec.exists():
            header = read(rec)
            if (
                header["index"] != index
                or header["sha256"] != digest(path)
                or header["code"] != digest(Path(__file__))
            ):
                raise ValueError("Stale DEFORM partial result")
            timer.costs[key] = header["cost"]
            with np.load(path, allow_pickle=False) as data:
                return data["x"]
        timer.start()
        z = rollout(engine, programs)
        timer.stop(key)
        save(path, x=z)
        dump(
            rec,
            {
                "index": index,
                "sha256": digest(path),
                "cost": timer.costs[key],
                "code": digest(Path(__file__)),
            },
        )
        return z

    fit = batch("calibrate", trials)
    timer.start()
    cal = Calibration.prepare(trials, y)
    learner, cols = train(cal, [state(p) for p in fit], kinds=("driver", "state"))
    timer.stop("learn")
    estimate = batch("unseen", [p[1] for p in probes])
    files = {}
    timer.start()
    for (item, t), z in zip(probes, estimate):
        path = dest / (item["id"] + ".npz")
        q = project(learner.predict(t, state(z)), t, cal.geometry.rest)
        save(path, physical=z, corrected=q)
        files[item["id"]] = digest(path)
    timer.stop("correction")
    dump(
        dest / "receipt.json",
        {
            "index": index,
            "files": files,
            "costs": timer.costs,
            "validation": cols[0],
            "code": digest(Path(__file__)),
            "upstream": REVS["DEFORM"],
        },
    )
    print(name, timer.costs, flush=True)


def evaluate(run):
    results = []
    reports = {}
    for name in ("DLO2", "DLO3", "DLO5"):
        src = run / "input" / name
        tgt = run / "outcome" / name
        dest = run / "deform" / name
        info = read(dest / "receipt.json")
        probes = inputs(src)[2]
        roster = read(tgt / "sources.json")["targets"]
        if (
            digest(src / "index.json") != info["index"]
            or info["code"] != digest(Path(__file__))
            or set(info["files"]) != {item["id"] for item, t in probes}
        ):
            raise ValueError("Changed reference inputs")
        for item, t in probes:
            key = item["id"]
            path = dest / (key + ".npz")
            truth = tgt / (key + ".npz")
            if (
                digest(path) != info["files"][key]
                or digest(truth) != roster[int(key)]["response"]
            ):
                raise ValueError("Changed reference output")
            with (
                np.load(path, allow_pickle=False) as p,
                np.load(truth, allow_pickle=False) as a,
            ):
                for kind in ("physical", "corrected"):
                    try:
                        values = score(t, p[kind], a["y"])
                        grip_displacement = (
                            np.linalg.norm(
                                p[kind][2:, t.fixed] - t.driver[2:, t.fixed, 1:],
                                axis=-1,
                            )
                            * 1.0e3
                        )
                        values["boundary_shift_mm"] = float(grip_displacement.mean())
                        values["max_boundary_shift_mm"] = float(grip_displacement.max())
                    except ValueError as exc:
                        values = failure(exc)
                    results.append(
                        {"object": name, "clip": key, "method": kind, **values}
                    )
        reports[name] = info
    for method in ("physical", "corrected"):
        print(
            method,
            {
                name: float(
                    np.mean(
                        [
                            v["mm"]
                            for v in results
                            if v["method"] == method and v["object"] == name
                        ]
                    )
                )
                for name in reports
            },
        )
    return {"exploratory": True, "rows": results, "receipts": reports}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "predict", "score"))
    parser.add_argument("--run", type=Path, default=DEFAULT / "experiment")
    parser.add_argument("--repo", type=Path, default=DEFAULT / "DEFORM")
    parser.add_argument("--out", type=Path, default=DEFAULT / "deform-scores.json")
    parser.add_argument(
        "--objects",
        choices=("DLO2", "DLO3", "DLO5"),
        nargs="+",
        default=["DLO2", "DLO3", "DLO5"],
    )
    args = parser.parse_args()
    if args.stage == "check":
        from dataclasses import replace

        from benchmarks.split import calibration

        ts, y = calibration("DLO4", args.repo.parent)
        e = setup(args.repo, "DLO4")
        base = rollout(e, ts[:4], 12)
        altered = []
        for t in ts[:4]:
            d = t.driver.copy()
            d[8:, 1, 2] += 0.05
            altered.append(replace(t, driver=d))
        mod = rollout(e, altered, 12)
        np.testing.assert_array_equal(base[:, :8], mod[:, :8])
        np.testing.assert_allclose(
            base[:, 2:, [0, -2]],
            np.stack(y[:4])[:, 2:14, [0, -2]],
            atol=1.0e-6,
            rtol=0.0,
        )
        # The original inextensibility pass moves the second vertex
        # of each doubly clamped edge to satisfy its assigned length.
        span = np.linalg.norm(base[:, 2:, [1, -1]] - base[:, 2:, [0, -2]], axis=-1)
        expected = e[1].m_restEdgeL[0, [0, -1]].detach().numpy()
        np.testing.assert_allclose(
            span, np.broadcast_to(expected, span.shape), atol=1.0e-6, rtol=0.0
        )
        check_delta = base[:, 2:, ts[0].fixed] - np.stack(y[:4])[:, 2:14, ts[0].fixed]
        print(
            "Maximum imposed path displacement (mm)",
            float(np.linalg.norm(check_delta, axis=-1).max() * 1e3),
        )
        print(
            "Identical prefixes through step 7. Distinct suffix change",
            float(np.max(np.abs(mod - base))),
        )
    elif args.stage == "predict":
        for obj in args.objects:
            stage(args.run, args.repo, obj)
    else:
        dump(args.out, evaluate(args.run))
