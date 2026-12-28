"""CPU causal convolutional control. Requires PyTorch, never a model download."""

from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from forge.world import Trial, axes
from forge.engine import Timer
from .io import inputs, save, digest, dump


def features(t):
    x = t.driver[:, :, 1:]
    a, b = t.frame
    pivot = (x[:, a : a + 1] + x[:, b : b + 1]) / 2
    r = axes(x, t.frame)
    boundary = x[:, t.fixed]
    velocity = np.diff(boundary, axis=0, prepend=boundary[:1]) / t.dt
    decay = np.maximum(np.arange(len(x)) - 1, 0)[:, None] * t.dt
    pos = (t.start[1] - pivot[1]) @ r[1]
    initial_v = (t.start[1] - t.start[0]) @ r[1] / t.dt
    obs = np.column_stack(
        [
            ((boundary - pivot) @ r).reshape(len(x), -1),
            (velocity @ r).reshape(len(x), -1),
            pivot[:, 0],
            r[:, 0, :2],
            pos.ravel() * np.exp(-decay / 0.4),
            initial_v.ravel() * decay * np.exp(-decay / 0.18),
        ]
    )
    return obs, pivot, r


class Block(nn.Module):
    def __init__(self, d, channels):
        super().__init__()
        self.d = d
        self.conv = nn.Conv1d(channels, channels, 3, dilation=d)
        self.mix = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        a = self.conv(F.pad(x, (2 * self.d, 0), mode="replicate"))
        return x + self.mix(F.silu(a))


def fit(ts, ys, controls, epochs=160):
    torch.manual_seed(593)
    trials = [Trial.measured(t.chains, controls, y, t.dt) for t, y in zip(ts, ys)]
    n = 6
    x0, z0, r0 = [np.stack(v) for v in zip(*(features(t) for t in trials))]
    y = (np.stack(ys) - z0) @ r0
    y = y.reshape(*y.shape[:2], -1)
    x_center = x0[:n].mean((0, 1))
    x_scale = np.maximum(x0[:n].std((0, 1)), 0.003)
    y_center = y[:n].mean((0, 1))
    y_scale = np.maximum(y[:n].std((0, 1)), 0.03)

    def tensor(f):
        return torch.tensor(
            np.clip((f - x_center) / x_scale, -5.0, 5.0), dtype=torch.float32
        ).transpose(1, 2)

    x = tensor(x0)
    target = torch.tensor((y - y_center) / y_scale, dtype=torch.float32).transpose(1, 2)
    net = nn.Sequential(
        nn.Conv1d(x.shape[1], 48, 1),
        *(Block(d, 48) for d in [1, 2, 4, 8, 16, 32]),
        nn.Conv1d(48, target.shape[1], 1),
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)
    best = (float("inf"), 0, None)
    free = trials[0].free

    def decode(a):
        return (a.transpose(1, 2).detach().numpy() * y_scale + y_center).reshape(
            a.shape[0], a.shape[2], -1, 3
        )

    for epoch in range(epochs):
        optim.zero_grad()
        output = net(x[:n])
        loss = F.smooth_l1_loss(output[:, :, 2:], target[:n, :, 2:])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        schedule.step()
        if (epoch + 1) % 5 == 0:
            with torch.no_grad():
                est = decode(net(x[n:])) @ r0[n:].swapaxes(-2, -1) + z0[n:]
                val = np.linalg.norm(
                    (est - np.stack(ys[n:]))[:, 2:, free, :], axis=-1
                ).mean()
            if val < best[0]:
                best = (float(val), epoch + 1, copy.deepcopy(net.state_dict()))
    if best[2] is None:
        raise ValueError("Non-finite validation")
    net.load_state_dict(best[2])
    net.eval()

    def predict(t):
        f, pivot, r = features(t)
        with torch.no_grad():
            est = decode(net(tensor(f[None])))[0] @ r.transpose(0, 2, 1) + pivot
        est += (t.start[1] - est[1]) * np.exp(
            -np.maximum(np.arange(len(f)) - 1, 0) / 13
        )[:, None, None]
        est[:2] = t.start
        est[:, controls] = t.driver[:, controls, 1:]
        return est

    return predict, dict(
        epochs=epochs,
        selected=best[1],
        validation_mm=best[0] * 1000.0,
        parameters=sum(p.numel() for p in net.parameters()),
    )


def run(input_dir, destination, name):
    torch.set_num_threads(1)
    timer = Timer()
    trials, ys, probes = inputs(input_dir)
    files, fit_info = {}, {}
    for layout in sorted({tuple(t.fixed) for i, t in probes}):
        timer.start()
        predict, fit_info[str(len(layout))] = fit(trials, ys, list(layout))
        timer.stop("tcn/training")
        for i, t in probes:
            if tuple(t.fixed) != layout:
                continue
            timer.start()
            output = predict(t)
            timer.stop("tcn/rollout")
            path = destination / (i["id"] + ".npz")
            save(path, tcn=output)
            files[i["id"]] = digest(path)
    dump(
        destination / "predictions.json",
        dict(
            object=name,
            inputs=digest(input_dir / "index.json"),
            files=files,
            fit=fit_info,
            costs=timer.costs,
            torch=str(torch.__version__),
        ),
    )
