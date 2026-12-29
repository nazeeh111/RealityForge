"""Exercise only the original evaluation recordings, including a negative check.

The temporary names and commitments in this rehearsal are incompatible
with those of the additional study. No authentication of the operator is
implied. Requires the optional temporal convolution dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from benchmarks.io import digest, dump, read
from benchmarks.split import interval, partition
from experiments.regrasp import data, evaluate, forecast, models
from experiments.regrasp.roster import NAMES, ROSTER
from forge.sources import DEFAULT, REVS


def selected(all_previous=False):
    """Verify just the chosen older data files against the pinned Git tree."""
    folder = DEFAULT / "DEFT"
    cases = {}
    targets = read(ROSTER)
    for name in NAMES:
        fit, old = partition(name)
        pilot = [q for q in old if q.middle]
        assert len(pilot) == {"BDLO1": 18, "BDLO3": 12}[name]
        if not all_previous:
            pilot = pilot[:1]
        cases[name] = (fit, [], pilot)
        info = targets["objects"][name]
        info["targets"] = [x.label for x in pilot]
        info["groups"] = [interval(x)[0] for x in pilot]
        for x in fit + pilot:
            path = x.path.relative_to(folder).as_posix()
            oid = subprocess.check_output(
                ["git", "-C", str(folder), "rev-parse", REVS["DEFT"] + ":" + path],
                text=True,
            ).strip()
            raw = x.path.read_bytes()
            assert (
                oid
                == hashlib.sha1(f"blob {len(raw)}".encode() + b"\x00" + raw).hexdigest()
            )
    return targets, cases


def check(path, all_previous=False):
    if not path.resolve().is_relative_to(DEFAULT.resolve()):
        raise ValueError("Keep local checks under work/")
    targets, cases = selected(all_previous)
    path.mkdir(parents=True, exist_ok=False)
    manifest = path / "practice.json"
    dump(manifest, targets)
    with ExitStack() as stack:
        for mod in (data, forecast, evaluate):
            stack.enter_context(patch.object(mod, "LOCK", manifest))
            stack.enter_context(
                patch.object(mod, "verify", return_value=targets["objects"])
            )
        for mod in (data, evaluate):
            stack.enter_context(patch.object(mod, "ROSTER", manifest))
            stack.enter_context(patch.object(mod, "inventory", return_value=targets))
            stack.enter_context(
                patch.object(mod, "split", side_effect=lambda name, root: cases[name])
            )
            stack.enter_context(patch.object(mod, "acquire", return_value=None))
        stack.enter_context(
            patch.object(data, "past", side_effect=lambda name, root, fit, old: fit)
        )
        run = path / "check"
        data.prepare(run)
        before = {p: digest(p) for p in run.rglob("*.npz")}
        forecast.predict(run)
        forecast.predict(run, True)
        assert all(digest(p) == h for p, h in before.items())
        target = run / "BDLO1" / "predictions/full/000.npz"
        raw = target.read_bytes()
        try:
            target.write_bytes(raw[:-1])
            try:
                forecast.verify_pass(run, False)
                raise AssertionError("Accepted changed forecast")
            except ValueError as e:
                if "Modified prediction" not in str(e):
                    raise
        finally:
            target.write_bytes(raw)
        evaluate.score_all(path / "report", run)
        decisions = read(path / "report/decision.json")
        k = sum(len(q[-1]) for q in cases.values()) * len(models.methods())
        assert len((path / "report/scores.csv").read_text().splitlines()) == k + 1
        print(
            "Earlier targets", k, "rows, downstream", decisions["transfer"]["estimate"]
        )
        print("Practice manifest only", digest(manifest))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--all-previous", action="store_true")
    args = a.parse_args()
    check(args.out, args.all_previous)
