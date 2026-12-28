"""A separate simulation-only intervention and hidden-support study.

No files from the real test set are read. The "reality" generator shares
the forward code with the candidates. A second condition deliberately
changes resolution, damping, fixture height, and bend response.
"""

from __future__ import annotations
from dataclasses import replace
import argparse
import numpy as np
from forge.world import Trial, solve
from forge.geometry import reconstruct, Law, compile_model
from forge.planning import best_probe, robust_probe, decide
from .io import dump

ACTIONS = (
    ("Hold", 0.0, 0.0, 0.0),
    ("Lift", 0.0, 0.0, 0.085),
    ("Dip", 0.0, 0.0, -0.085),
    ("Slide", 0.0, 0.095, 0.0),
    ("Retract", 0.0, -0.095, 0.0),
    ("Close", 0.072, 0.0, 0.0),
    ("Sweep", 0.03, 0.07, -0.06),
    ("Pull", -0.05, 0.04, 0.02),
)


# A common initial pose is part of each reset. The fixture remains fixed.
def start():
    x = np.linspace(-0.29, 0.29, 11)
    p = np.stack([x, 0.014 * np.sin(8 * x), 0.32 - 0.14 * np.cos(np.pi * x / 0.58)], 1)
    side = np.array(
        [[-0.11, 0.06, 0.163], [-0.085, 0.102, 0.13], [-0.06, 0.148, 0.108]]
    )
    b = np.array([[0.117, -0.04, 0.166], [0.14, -0.081, 0.128]])
    return np.vstack([p, side, b])


def experiment(action):
    tree = [list(range(11)), [3, 11, 12, 13], [7, 14, 15]]
    p = start()
    s = np.linspace(0.0, 1.0, 161)
    f = np.clip((s - 0.18) / 0.54, 0.0, 1.0)
    q = (0.5 - 0.5 * np.cos(np.pi * f))[:, None]
    _, dx, dy, dz = action
    y = np.repeat(p[None], len(s), axis=0)
    y[:, :2] += q[:, None, :] * np.array([dx, dy, dz])
    y[:, 9:11] += q[:, None, :] * np.array([-dx, dy, 0.55 * dz])
    return Trial.measured(tree, [0, 1, 9, 10], y)


def worlds(t, mismatch=False):
    g = reconstruct(t.chains, t.material_frame, [t.start])
    for bend, drag in [(480.0, 2.2), (10000.0, 3.5)]:
        for support in ("air", "plane", "sphere"):
            law = Law(
                bend=bend * (1.24 if mismatch else 1),
                drag=drag * (0.72 if mismatch else 1),
                geometry="refined" if mismatch else "median",
                material="set" if mismatch else "straight",
                memory=0.2,
                contact="elastic",
                junction=12000.0,
                branch=1.1,
            )
            m = compile_model(g, law, t)
            settings = list(m.settings)
            if support == "plane":
                settings[4] = 0.094 if mismatch else 0.088
            elif support == "sphere":
                settings[7:11] = [0.048, 0.0, 0.045 if mismatch else 0.035, 0.092]
            if mismatch:
                settings[:2] = [2, 14]
            yield replace(m, settings=tuple(settings))


def suite(mismatch):
    t = experiment(ACTIONS[0])
    models = list(worlds(t, mismatch))
    out = []
    contacts = []
    for a in ACTIONS:
        runs = [solve(m, experiment(a)) for m in models]
        out.append([q[0] for q in runs])
        contacts.append([np.any(q[1] & 6, axis=1) for q in runs])
    return np.array(out) * 1000, np.array(contacts)


def prob(x, th, noise):
    return np.clip(0.5 + (x - th) / (2 * noise), 0.0, 1.0)


def expected(c, truth, w, p, true_p):
    yes = decide(w * p, c)[0] if np.sum(w * p) > 1.0e-12 else decide(w, c)[0]
    no = decide(w * (1 - p), c)[0] if np.sum(w * (1 - p)) > 1.0e-12 else decide(w, c)[0]
    return float((truth[yes] * true_p + truth[no] * (1 - true_p)).mean())


def study(pred, actual):
    # A reversible two-sided readout (above/below a coordinate threshold)
    # with U[-6,6] mm independent measurement error. For the random policy,
    # choose a coordinate uniformly and use its prior mean as threshold.
    w = np.ones(6) / 6
    selection = np.array([2, 3, 4, 5, 6, 7])
    frames = np.array([64, 104, 144])
    markers = np.array([5, 13, 15])

    def observations(x):
        q = x[selection][:, :, frames][:, :, :, markers, :]
        return q.transpose(0, 2, 3, 4, 1).reshape(-1, 6)

    possible, true_reads = observations(pred), observations(actual)
    sd = np.std(possible, axis=1)
    noise = 6.0
    rows = []
    for i in (5, 13, 15):
        # Targets predeclared in fixture coordinates, independent of the oracle.
        for y in (-70.0, 0.0, 70.0):
            for z in (60.0, 120.0, 180.0, 240.0):
                target = start()[i] * 1000
                target[1] += y
                target[2] = z

                def costs(poses):
                    return np.linalg.norm(poses[:, :, -20:, i] - target, axis=-1).mean(
                        2
                    )

                c = costs(pred)
                truth = costs(actual)
                oracle = float(truth.min(0).mean())
                a, _, _ = decide(w, c)
                k, cut, info, p = best_probe(w, c, possible, noise)
                opt = expected(c, truth, w, p, prob(true_reads[k], cut, noise))
                k2, cut2, savings, negative, positive = robust_probe(
                    w, c, possible, noise, 12.0
                )
                chance = prob(true_reads[k2], cut2, noise)
                robust = float(
                    (truth[positive] * chance + truth[negative] * (1 - chance)).mean()
                )
                policies = []
                for j in range(len(possible)):
                    th = possible[j].mean()
                    policies.append(
                        expected(
                            c,
                            truth,
                            w,
                            prob(possible[j], th, noise),
                            prob(true_reads[j], th, noise),
                        )
                    )
                rows.append(
                    dict(
                        marker=i,
                        y_mm=y,
                        z_mm=z,
                        no_probe=float(truth[a].mean() - oracle),
                        value=opt - oracle,
                        robust=robust - oracle,
                        robust_reduction=savings,
                        random=float(np.mean(policies) - oracle),
                        spread=policies[int(sd.argmax())] - oracle,
                        predicted_reduction=info,
                        oracle_mm=oracle,
                        probe_index=k,
                        cut_mm=cut,
                    )
                )
    return dict(
        mean={
            key: float(np.mean([r[key] for r in rows]))
            for key in (
                "no_probe",
                "value",
                "robust",
                "random",
                "spread",
                "predicted_reduction",
                "robust_reduction",
                "oracle_mm",
            )
        },
        tasks=rows,
    )


def run():
    x, c = suite(False)
    y, d = suite(True)
    same = study(x, x)
    shifted = study(x, y)
    # Test contact inference with the best complete calibration fit. Hold
    # action 6 out and use only actions 0 and 2 in model selection.
    reconstruction = []
    for j in range(6):
        loss = np.linalg.norm(x[[0, 2]] - y[[0, 2], j : j + 1], axis=-1).mean((0, 2, 3))
        fixed = int(np.argmin(loss[::3])) * 3
        revised = int(np.argmin(loss))

        def score(i):
            free = experiment(ACTIONS[6]).free
            err = np.linalg.norm((x[6, i] - y[6, j])[2:, free], axis=-1).mean()
            hit = c[6, i, 2:]
            real = d[6, j, 2:]
            return dict(
                model=i,
                mm=float(err),
                tp=int((hit & real).sum()),
                fp=int((hit & ~real).sum()),
                fn=int((~hit & real).sum()),
                tn=int((~hit & ~real).sum()),
            )

        reconstruction.append(
            dict(hidden=j, fixed=score(fixed), revised=score(revised))
        )
    return dict(
        matched=same,
        shifted=shifted,
        support_recovery=reconstruction,
        scope="Simulated only. Six worlds share a starting pose. Regrets in mm.",
    )


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    data = run()
    dump(parser.parse_args().out, data)
    for scenario in ("matched", "shifted"):
        print(scenario, data[scenario]["mean"])
    for r in data["support_recovery"]:
        print(r)
