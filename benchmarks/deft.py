"""Optional CPU replay of the authors' DEFT checkpoints on **sanitized** inputs.

Uses the upstream simulation and dense Theseus solver. This reference had
far more training and object-specific initialization than our matched fits.
There is no upstream code, data or checkpoint in this distribution.
"""

from __future__ import annotations
import importlib.util
import sys
import types
from pathlib import Path
import numpy as np
from forge.sources import verify


def minimal_imports():
    """Skip unrelated I/O, URDF and JIT dependencies on the torch-only path."""

    def unavailable(*args, **kwargs):
        raise RuntimeError("Optional code path not available in minimal CPU mode")

    def add(name, **members):
        m = types.ModuleType(name)
        m.__spec__ = importlib.util.spec_from_loader(name, None)
        vars(m).update(members)
        sys.modules[name] = m

    # No third-party data loaders. No kinematics or Numba solver is used.
    add("matplotlib")
    add("matplotlib.pyplot")
    add("matplotlib.colors", to_rgb=unavailable)
    add("pandas", read_pickle=unavailable)
    add("torchkin", Robot=unavailable, get_forward_kinematics_fns=unavailable)
    add("numba", njit=lambda func: unavailable, prange=unavailable)


def setup(repo, name, middle, batch, minimal=False):
    import torch

    repo = Path(repo).resolve()
    sys.dont_write_bytecode = True
    verify(repo, "DEFT")
    if name not in {f"BDLO{i}" for i in range(1, 7)}:
        raise ValueError("Unknown DEFT object")
    if middle and name not in ("BDLO1", "BDLO3"):
        raise ValueError("No corresponding checkpoint")
    if minimal:
        minimal_imports()
    # Extract the pinned initializer only. DO NOT run training or construct
    # their evaluation dataset. No data loaders ever get control.
    path = repo / "scripts/DEFT_train.py"
    raw = path.read_text().splitlines(keepends=True)
    if "Load datasets" not in raw[526] or "Load pretrained models" not in raw[960]:
        raise ValueError("Unexpected initializer revision")
    src = (
        "".join(raw[:526])
        + "        eval_batch_local = train_batch\n"
        + "".join(raw[549:618])
        + "        return sim_train, parent_theta_clamp_local, child1_theta_clamp_local, child2_theta_clamp_local\n"
        + "".join(raw[767:960])
        + "    return DEFT_sim_train, parent_theta_clamp, child1_theta_clamp, child2_theta_clamp\n"
    )
    env = dict(
        __file__=str(path),
        __name__="rf_deft_init",
        device="cpu",
        n_branch=3,
        clamp_parent=True,
        clamp_child1=False,
        clamp_child2=False,
    )
    sys.path.insert(0, str(repo))
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    exec(compile(src, str(path), "exec"), env)
    torch.manual_seed(1)
    np.random.seed(1)
    grip = "middle" if middle else "ends"
    kind = "wo_residual" if name == "BDLO6" else "full_model"
    model, *clamps = env["train"](
        batch,
        int(name[-1]),
        500,
        50,
        False,
        False,
        True,
        name != "BDLO6",
        grip,
        False,
        "full",
        True,
        True,
    )
    weights = (
        repo / "save_model" / name / f"DEFT_{grip}_{name[-1]}_pretrained_{kind}.pth"
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if "adjacency_batch" not in k}
    missing, extra = model.load_state_dict(state, strict=False)
    if extra or any("adjacency_batch" not in k for k in missing):
        raise RuntimeError(f"Checkpoint mismatch {missing}, {extra}")
    model.eval()
    return model, clamps


def predict(engine, trials):
    """Only the first two configurations and clamp tracks reach iterative_predict."""
    import torch

    model, clamps = engine
    t = trials[0]
    h = len(t.driver) - 2
    b, k = len(trials), len(t.chains[0])
    assert b == model.batch and all(
        z.chains == t.chains and z.dt == 0.01 for z in trials
    )
    initial = np.stack([z.start for z in trials])
    control = np.stack([z.driver[2:, :, 1:] for z in trials])
    x = torch.zeros((b, 2, len(t.chains), k, 3))
    u = torch.zeros((b, h, len(t.chains), k, 3))
    for j, branch in enumerate(t.chains):
        x[:, :, j, : len(branch)] = torch.from_numpy(initial[:, :, branch])
    u[:, :, 0] = torch.from_numpy(control[:, :, t.chains[0]])
    with torch.no_grad():
        pred, _ = model.iterative_predict(
            h, x[:, 1:2].clone(), x[:, :1].clone(), u, t.dt, *clamps, False
        )
    out = np.zeros((b, h + 2, *t.start.shape[1:]))
    out[:, :2] = initial
    for j, branch in enumerate(t.chains):
        a = int(j > 0)
        out[:, 2:, branch[a:]] = pred[:, :, j, a : len(branch)].numpy()
    return out
