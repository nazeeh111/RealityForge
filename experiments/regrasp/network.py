"""Same TCN and seed as benchmarks.neural with two checkpoint selectors.

The old selector sees the unadjusted output. The aligned selector evaluates
the deployed, start-corrected prediction. All weights use the same six
fitting clips. Both selectors see the same two additional whole trials.
"""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.neural import Block, features
from forge.world import Trial


def deploy(t, est):
    x = est.copy()
    x += (t.start[1] - x[1]) * np.exp(-np.maximum(np.arange(len(x)) - 1, 0) / 13)[
        :, None, None
    ]
    x[:2] = t.start
    x[:, t.fixed] = t.driver[:, t.fixed, 1:]
    return x


def fit(ts, ys, controls, epochs=160):
    torch.manual_seed(593)
    trials = [
        Trial.measured(t.chains, controls, y, t.dt) for t, y in zip(ts, ys, strict=True)
    ]
    n = 6
    x0, z0, r0 = [np.stack(v) for v in zip(*(features(t) for t in trials), strict=True)]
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
    details = {"epochs": epochs, "parameters": sum(p.numel() for p in net.parameters())}
    history = {"tcn": [], "tcn_aligned": []}
    snapshots = {}
    free = trials[0].free

    def decode(a):
        return (a.transpose(1, 2).detach().numpy() * y_scale + y_center).reshape(
            a.shape[0], a.shape[2], -1, 3
        )

    def loss_mm(pred):
        return float(
            1000
            * np.linalg.norm((pred - np.stack(ys[n:]))[:, 2:, free, :], axis=-1).mean()
        )

    for epoch in range(1, epochs + 1):
        optim.zero_grad()
        output = net(x[:n])
        loss = F.smooth_l1_loss(output[:, :, 2:], target[:n, :, 2:])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        schedule.step()
        if epoch % 5 == 0:
            with torch.no_grad():
                raw = decode(net(x[n:])) @ r0[n:].swapaxes(-2, -1) + z0[n:]
                aligned = np.stack(
                    [deploy(t, y0) for t, y0 in zip(trials[n:], raw, strict=True)]
                )
            for key, pred in [("tcn", raw), ("tcn_aligned", aligned)]:
                value = loss_mm(pred)
                if value < min(history[key], default=float("inf")):
                    snapshots[key] = copy.deepcopy(net).eval()
                history[key].append(value)

    def predict(t):
        f, pivot, r = features(t)
        encoded = tensor(f[None])
        with torch.no_grad():
            return {
                name: deploy(
                    t, decode(model(encoded))[0] @ r.transpose(0, 2, 1) + pivot
                )
                for name, model in snapshots.items()
            }

    if set(snapshots) != set(history):
        raise ValueError("Non-finite TCN validation")
    check = np.stack([predict(t)["tcn_aligned"] for t in trials[n:]])
    np.testing.assert_allclose(
        loss_mm(check), min(history["tcn_aligned"]), atol=0.01, rtol=0
    )
    for key, values in history.items():
        details[key] = {
            "selected": 5 * (1 + int(np.argmin(values))),
            "validation_mm": min(values),
            "every_five_epochs_mm": values,
        }
    return predict, details
