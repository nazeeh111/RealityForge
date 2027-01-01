"""Exploratory. Fit one mixture per motion, or one for all six commands.

The input study is complete. There is no adaptation of issued forecasts.
The calculation uses the outcomes and is unsuitable for prediction.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.io import digest, dump, read
from experiments.expansion import lab, method, run
from experiments.offset import method as archive
from forge import hull
from forge.sources import DEFAULT
from scripts.check_board import require

LIBRARIES = {
    "material": list(range(6)),
    "original": [*range(6), 9, 10, 11],
    "expanded": list(range(12)),
}


def rows(k, side, name, worlds, truth):
    err = worlds - truth
    for num, c in enumerate([*lab.MOVES[3:], ("joint",)]):
        d = err[:, num] if num < 6 else err
        w, z = hull.bound(d)
        low, high, dual = hull.certify(d, w, z)
        yield {
            "case": k,
            "side": side,
            "library": name,
            "move": c[0],
            "lower": low,
            "upper": high,
            **{
                prefix + str(i): float(v[i]) if i < len(v) else None
                for prefix, v in (("weight", w), ("witness", z), ("projection", dual))
                for i in range(12)
            },
        }


def generate(root, out):
    if not out.resolve().is_relative_to(DEFAULT.resolve()) or out.exists():
        raise ValueError("Use a new private analysis directory")
    receipt = root / "results/receipt.json"
    doc = read(receipt)
    require(
        not doc["dev"] and doc["method"] == run.freeze() == read(run.LOCK),
        "Changed study",
    )
    for path, field in [
        ("inputs.json", "inputs"),
        ("committed.json", "issued"),
        ("templates/complete.json", "nominal"),
        ("outcomes/complete.json", "reference"),
    ]:
        require(digest(root / path) == doc[field], "Mismatched study receipts")
    run.simulations(root, False, True)
    archive_data = archive.train()
    out.mkdir()
    cost = {}
    start = lab.old.clock()
    with (out / "bounds.csv").open("x", newline="") as f:
        writer = None
        for s in lab.old.scene.sim.specimens(*run.TEST):
            k = f"{s.idx:03d}"
            bank = method.forecast(root, k, run.trial(root, k), archive_data)
            require(
                bank.stamp() == read(root / "issued" / (k + ".json"))["commitment"],
                "Changed curves",
            )
            # The last three forecasts already lie on segments between the
            # nominal mechanics and empirical curves. They add no choices.
            np.testing.assert_allclose(
                bank.y[12:], (bank.y[:3] + bank.y[9:12]) / 2, rtol=0, atol=1.0e-9
            )
            obs, _ = lab.load(root, s, lab.TRUTH)
            truth = 1000 * obs[:, 3:, 2:, 2:12]
            for h, x in zip(lab.old.ALL, truth, strict=True):
                for name, labels in LIBRARIES.items():
                    for row in rows(k, h, name, bank.y[labels], x):
                        if writer is None:
                            writer = csv.DictWriter(f, list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
            f.flush()
            cost[k] = lab.old.cost(start)
            print("Checked retrospective mixtures", k, cost[k], flush=True)
    dump(
        out / "receipt.json",
        {
            "cost": cost["023"],
            "study": digest(receipt),
            "program": digest(Path(__file__)),
            "method": digest(Path(hull.__file__)),
            "bounds": digest(out / "bounds.csv"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=lab.HOME / "test")
    p.add_argument("--out", type=Path, default=DEFAULT / "curve-audit")
    args = p.parse_args()
    generate(args.study, args.out)
