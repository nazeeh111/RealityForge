"""Causal data-only and physics-conditioned response maps."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from forge.lead import BASE, lag, restore
from forge.optical import center, chord
from forge.planar import solve

RIDGES = (0.01, 0.2, 5.0)


def features(t, optical, pose=True):
    xy = center(t.ends).reshape(len(t.ends), -1)
    fields = [xy]
    if optical:
        fields.extend((0.08 * t.angle[:, 0, :1], 0.08 * t.angle[:, :, 1]))
    x = np.hstack(fields)
    out = [x - x[1], x]
    for i in (1, 2, 4, 8, 16, 32, 64):
        out.append(x - lag(x, i))
    if pose:
        z = t.start[1] - chord(t.ends[1])
        out.append(np.broadcast_to(z.ravel(), (len(x), z.size)))
    return np.column_stack(out)


def fit(records, optical):
    x = np.vstack([features(p.trial, optical)[2:] for p in records])
    y = np.vstack([p.y[2:] for p in records])
    affine = np.vstack(
        [(chord(p.trial.ends) + p.y[1] - chord(p.trial.ends[1]))[2:] for p in records]
    )
    # The correction must be trained against the same physical input
    # policy it receives during rollout, including zero socket turns.
    physical = np.vstack(
        [
            (
                p.estimate
                if optical
                else solve(replace(p.trial, angle=np.zeros_like(p.trial.angle)), BASE)[
                    0
                ]
            )[2:]
            for p in records
        ]
    )
    b = np.column_stack([(y - q).reshape(len(y), -1) for q in (affine, physical)])
    mean = b.mean(0)
    center = x.mean(0)
    sigma = np.maximum(0.010, x.std(0))
    z = (x - center) / sigma
    gram = z.T @ z
    product = z.T @ (b - mean)
    matrices = [
        np.linalg.solve(gram + k * len(z) * np.eye(gram.shape[0]), product)
        for k in RIDGES
    ]
    return center, sigma, mean, matrices


def linear(t, model, optical, physical=None):
    center, sigma, mean, matrices = model
    x = features(t, optical)
    pred = chord(t.ends) + t.start[1] - chord(t.ends[1])
    out = {}
    z = np.clip((x - center) / sigma, -6.0, 6.0)
    decay = np.exp(-np.maximum(np.arange(len(x)) - 1, 0) / 8.0)[:, None, None, None]
    for i, m in enumerate(matrices):
        u = (z @ m + mean).reshape(len(x), 2, 4, 16, 2)
        for j, base in enumerate((pred, physical)):
            if base is not None:
                key = ("ridge_" if j == 0 else "hybrid_") + str(i)
                out[key] = restore(t, base + u[:, j] - decay * u[1, j])
    return out


def neural(records, optical, epochs=120):
    """Train a single causal TCN on variable-length complete motions."""
    import copy

    import torch
    from torch import nn
    from torch.nn import functional as F

    from benchmarks.neural import Block

    torch.set_num_threads(1)
    torch.manual_seed(7826)
    xs = [features(p.trial, optical) for p in records]
    ys = [(p.y - chord(p.trial.ends)).reshape(len(p.y), -1) for p in records]
    n = 6
    x = np.vstack(xs[:n])
    y = np.vstack(ys[:n])
    xm = x.mean(0)
    xsig = np.maximum(0.01, x.std(0))
    ym = y.mean(0)
    ysig = np.maximum(0.015, y.std(0))

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32)

    def encode(a):
        return tensor(np.clip((a - xm) / xsig, -5.0, 5.0)).T

    length = max(len(z) for z in xs[:n])
    inp = torch.stack([F.pad(encode(z), (0, length - len(z))) for z in xs[:n]])
    target = torch.stack(
        [F.pad(tensor((u - ym) / ysig).T, (0, length - len(u))) for u in ys[:n]]
    )
    mask = tensor(
        np.stack(
            [(np.arange(length) >= 2) & (np.arange(length) < len(u)) for u in ys[:n]]
        )
    )[:, None, :]
    net = nn.Sequential(
        nn.Conv1d(inp.shape[1], 48, 1),
        *[Block(d, 48) for d in (1, 2, 4, 8, 16)],
        nn.Conv1d(48, target.shape[1], 1),
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)

    def deploy(network, t):
        z = encode(features(t, optical))
        with torch.no_grad():
            offset = network(z[None])[0].T.numpy() * ysig + ym
        x = chord(t.ends) + offset.reshape(len(z.T), 4, 16, 2)
        x += (t.start[1] - x[1]) * np.exp(-np.maximum(np.arange(len(x)) - 1, 0) / 8.0)[
            :, None, None, None
        ]
        return restore(t, x)

    best = float("inf")
    epoch_best = 0
    chosen = None
    for j in range(1, epochs + 1):
        optim.zero_grad()
        loss = (F.smooth_l1_loss(net(inp), target, reduction="none") * mask).sum() / (
            mask.sum() * target.shape[1]
        )
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        schedule.step()
        if j % 5 == 0:
            gap = float(
                np.mean(
                    [
                        np.linalg.norm(
                            1000 * (deploy(net, p.trial) - p.y)[2:, :, 1:-1], axis=-1
                        ).mean()
                        for p in records[n:]
                    ]
                )
            )
            if gap < best:
                best = gap
                chosen = copy.deepcopy(net).eval()
                epoch_best = j
    if chosen is None:
        raise ValueError("Training failed")
    return (lambda t: deploy(chosen, t)), {
        "epochs": epochs,
        "selected": epoch_best,
        "validation_mm": best,
        "parameters": sum(q.numel() for q in net.parameters()),
    }
