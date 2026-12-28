"""A reproducible proposal prior made only from four development objects."""

from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter, process_time
from forge.geometry import Law
from forge.identify import Calibration, fit
from forge.sources import DEV, DEFAULT
from .split import calibration

PRIOR = Path(__file__).with_name("prior.json")


def build(root=DEFAULT):
    bank = []
    start = perf_counter(), process_time()
    for name in DEV:
        cal = Calibration.prepare(*calibration(name, root))
        for family in ("fixed", "revision"):
            rank = fit(cal, family, 40)
            law = rank[0].law
            print(name, family, law, flush=True)
            bank.append(dict(specimen=name, family=family, law=asdict(law)))
    print("seconds (wall, CPU)", perf_counter() - start[0], process_time() - start[1])
    return bank


def prior(exclude=None):
    return [
        Law(**row["law"])
        for row in json.loads(PRIOR.read_text())
        if row["specimen"] != exclude
    ]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, default=DEFAULT)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(build(args.data), indent=2, sort_keys=True) + "\n"
    )
