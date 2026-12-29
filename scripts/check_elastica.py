"""Reconstruct all six elastica decisions from the archived case rows."""

import itertools
import math
from statistics import fmean

from experiments.elastica import check
from forge.sources import ROOT
from scripts.check_board import indexed, load, match, require, table


def verify(folder=ROOT / "results/elastica"):
    require(load(check.PROOF) == check.fingerprint(), "Different analytical test")
    data = table(folder / "cases.csv")
    grid = indexed(data, "length_m", "rotation_rad", "shortening", "segments")
    ids = list(
        itertools.product(
            (0.24, 0.60, 1.15), (0.0, 0.61, 1.571, 2.7), (0.02, 0.12, 0.24, 0.40, 0.55)
        )
    )
    require(len(grid) == len(ids) * 3, "Unexpected case count")
    main = []
    all_finer = True
    for keys in ids:
        cell = [
            {k: float(v) for k, v in grid[tuple(map(str, (*keys, n)))].items()}
            for n in (15, 31, 39)
        ]
        for r in cell:
            require(
                all(math.isfinite(v) and v >= 0 for v in r.values()),
                "Invalid numerical datum",
            )
            match(
                r["branch_fraction"],
                max(r["left_rms_mm"], r["right_rms_mm"]) / (1000.0 * keys[0]),
            )
            match(r["branch_rms_mm"], (r["left_rms_mm"] + r["right_rms_mm"]) / 2.0)
            require(
                1 <= r["query"] < r["segments"] and r["query"].is_integer(),
                "Invalid observation",
            )
            exclude = {1, int(r["query"]), int(r["segments"]) // 2}
            require(
                r["scored_nodes"] == r["segments"] - 1 - len(exclude), "Different masks"
            )
            require(
                0 <= r["by_query"] <= min(r["two"], 1)
                and r["two"] <= r["negative"] <= 20,
                "Contradictory instability count",
            )
            require(r["min_separation_after_mm"] >= 0, "Separation invalid")
            for noise in (2, 10, 30):
                require(
                    r[f"selected_{noise}mm"] + 1.0e-9 >= r[f"central_{noise}mm"],
                    "Negative control failed",
                )
        main.append(cell[0])
        all_finer &= cell[2]["branch_fraction"] < cell[0]["branch_fraction"]
    means = {
        k: fmean(x[k] for x in main) for k in main[0] if k.endswith(("_mm", "10mm"))
    }
    outcomes = {
        "two_descents": sum(z["by_query"] for z in main) == len(main),
        "worst_below_half_percent": all(
            max(x["left_rms_mm"], x["right_rms_mm"]) <= 5 * x["length_m"] for x in main
        ),
        "better_than_cosine": means["branch_rms_mm"] <= 0.9 * means["cosine_rms_mm"],
        "resolution": all_finer,
        "single_observation": 2 * means["selected_10mm"]
        <= means["no_read_lower_bound_mm"],
        "better_than_center": means["selected_10mm"] <= 0.9 * means["central_10mm"],
    }
    record = load(folder / "checks.json")
    match(record, {"inputs": len(main), "checks": outcomes, "averages": means})
    timing = load(folder / "cost.json")
    require(
        timing["cases"] == len(grid)
        and timing["reference_included"]
        and timing["cpu_s"] > 0
        and timing["wall_s"] > 0,
        "Incomplete timing",
    )
    print(
        "Analytical controls",
        len(grid),
        "checks",
        sum(outcomes.values()),
        "of",
        len(outcomes),
        "worst fraction",
        max(x["branch_fraction"] for x in main),
    )
    print(
        "Cases in which the cosine fits better",
        sum(x["cosine_rms_mm"] < x["branch_rms_mm"] for x in main),
        "of",
        len(main),
    )
    return means


if __name__ == "__main__":
    verify()
