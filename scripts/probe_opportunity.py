"""Post hoc audit of where a reading could change a move.

A question with a theoretically valuable answer may still be badly chosen.
The realized gains include a charge for ordering a measurement.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from benchmarks.io import digest, read
from forge.sources import ROOT
from scripts.check_board import indexed, match, require, table

D = ROOT / "results/clearance"


def collect(root, folder):
    """After the freeze, join the proposed questions to the true game."""
    records = read(root / "issued.json")
    if digest(root / "issued.json") != read(folder / "receipt.json")["commitments"]:
        raise ValueError("Different policy archive")
    rows = []
    for k, sha in sorted(records["records"].items()):
        path = root / "forecast" / (k + ".json")
        require(digest(path) == sha, "Wrong policy file")
        p = {q["tag"]: q for q in read(path)["predictions"]}["corrected"]["plans"]
        for j, q in enumerate(p):
            a = q["protect"]
            rows.append(
                {
                    "case": k,
                    "goal": j,
                    "requested": int("site" in a),
                    "same_without_lottery": int(a == q["unrestricted"]),
                }
            )
    return rows


def check(folder=D):
    selections = indexed(table(folder / "requests.csv"), "case", "goal")
    games = indexed(table(folder / "oracle.csv"), "case", "goal")
    plans = indexed(table(folder / "decisions.csv"), "case", "group", "rule")
    require(
        set(selections)
        == set(games)
        == set(
            itertools.product(
                [f"{i:03d}" for i in range(24)], [str(j) for j in range(18)]
            )
        ),
        "Wrong goals",
    )
    for r in selections.values():
        require(
            r["requested"] in ("1", "0") and r["same_without_lottery"] in ("0", "1"),
            "Unexpected answer",
        )
    for k in sorted({n[0] for n in games}):
        fraction = np.mean(
            [float(v["requested"]) for (a, _), v in selections.items() if a == k]
        )
        match(plans[k, "known", "corrected_protect"]["probe"], float(fraction))
    chosen = np.array([selections[q]["requested"] == "1" for q in games])
    gains = np.array(
        [float(r["upper_mm"]) - float(r["with_skip_mm"]) for r in games.values()]
    )
    useful = gains > 1.0e-7
    print("Selected", int(chosen.sum()), "of", len(games))
    print(
        "Positive ceiling", int(useful.sum()), "selected", int((chosen & useful).sum())
    )
    print(
        "Potential savings covered",
        float(gains[chosen].sum() / gains.sum()) if gains.sum() > 0 else None,
    )
    print(
        "Unchanged by lottery test",
        sum(int(r["same_without_lottery"]) for r in selections.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, help="Read the private study to create a summary"
    )
    p.add_argument("--report", type=Path, default=D)
    a = p.parse_args()
    if a.root:
        rows = collect(a.root, a.report)
        with (a.report / "requests.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    check(a.report)
