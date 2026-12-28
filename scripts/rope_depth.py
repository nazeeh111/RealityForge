"""One additional geometry check and a purely simulated goal-reaching example."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.io import digest, dump, freeze_files, read
from forge.depth_lab import load, scene, write_new
from forge.sources import DEFAULT, ROOT

REV = "2f1ce730b51b7ea873b68d5e13e45ba304220641"
REPO = "https://github.com/Jianghanxiao/PhysTwin-MPC.git"
LOCK = ROOT / "scripts/depth.lock.json"
FILES = {
    "source_rope": {
        "depth.npy": "7d73d11a0ebcfe6a59deea0cd9de3f1e7943a204",
        "intrinsics.npy": "64e5cd93820f765fccfc2d75e421596882cd2441",
        "mask.png": "1317e6f88eb09af081a59495e870af17d5587b25",
    },
    "target_rope": {
        "depth.npy": "e2aa2d6118c18f562b8191b9474f8862daf4d05c",
        "intrinsics.npy": "89a1a9b0c3a062aedabd401b16339e7da80a14b4",
        "mask.png": "18de301d2a17644d9cb70766fed805ee5a0b5d61",
    },
}


def lock():
    return {
        x: digest(ROOT / x)
        for x in (
            "benchmarks/lock.json",
            "forge/depth.py",
            "forge/depth_lab.py",
            "forge/lab.py",
            "scripts/rope_depth.py",
            "docs/depth.md",
        )
    }


def obtain(folder):
    wanted = {a + "/" + k: v for a, d in FILES.items() for k, v in d.items()}

    def git(*cmd):
        return subprocess.check_output(
            ["git", "-C", str(folder), *cmd], text=True
        ).strip()

    specs = ["/" + p for p in wanted]
    if not folder.exists():
        folder.mkdir(parents=True)
        git("init", "-q")
        git("remote", "add", "origin", REPO)
        git("sparse-checkout", "set", "--no-cone", *specs)
        git("fetch", "--depth=1", "--filter=blob:none", "origin", REV)
        git("checkout", "-q", "--detach", REV)
    if git("rev-parse", "HEAD") != REV or git("remote", "get-url", "origin") != REPO:
        raise ValueError("Unexpected camera source")
    if not all((folder / p).is_file() for p in wanted):
        if not git("sparse-checkout", "list"):
            raise ValueError("Use a fresh sparse checkout")
        git("sparse-checkout", "add", *specs)
    for p, code in wanted.items():
        file = folder / p
        if file.is_symlink() or not file.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Unexpected target path")
        b = file.read_bytes()
        if (
            hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
            != code
        ):
            raise ValueError("Unexpected camera bytes")
    return {p: digest(folder / p) for p in wanted}


def outcome(q):
    if q["scored_pixels"] < 100:
        raise ValueError("Insufficient hidden depth")
    other = min(("surface", "ray_shift", "recentered"), key=lambda x: q[x]["median_mm"])
    gain = q[other]["median_mm"] - q["corrected"]["median_mm"]
    return {
        "reference": other,
        "gain_mm": gain,
        "passed": bool(
            gain >= 0.5
            and gain >= 0.1 * q[other]["median_mm"]
            and q["corrected"]["p90_mm"] <= q[other]["p90_mm"]
            and q["mask_iou"]
            >= max(q["surface_mask_iou"], q["recentered_mask_iou"], q["ray_mask_iou"])
            - 0.02
            and q["corrected"]["visible"]["truncated_mm"]
            <= q[other]["visible"]["truncated_mm"]
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DEFAULT / "depth/rope")
    p.add_argument("--run", type=Path, default=DEFAULT / "rope-depth")
    p.add_argument("--report", type=Path)
    opts = p.parse_args()
    if lock() != read(LOCK) or freeze_files() != read(ROOT / "benchmarks/lock.json"):
        raise ValueError("Changed geometry test")
    if not opts.run.resolve().is_relative_to(DEFAULT.resolve()):
        p.error("Keep the local model in work/")
    dest = opts.report or opts.run / "summary.json"
    if dest.exists() or (opts.run.exists() and any(opts.run.iterdir())):
        p.error("Use new output paths for this replay")
    hashes = obtain(opts.source)
    opts.run.mkdir(parents=True, exist_ok=True)
    result = {
        "source_rev": REV,
        "lock": digest(LOCK),
        "inputs": hashes,
        "motion_evidence": "simulation only",
    }
    inspect(opts.source, opts.run, dest, result)


def inspect(source_folder, run, dest, result):
    start = process_time(), perf_counter()
    checkpoint = run / "geometry.json"
    if checkpoint.exists() or dest.resolve() == checkpoint.resolve():
        raise FileExistsError("Preserve the source-only decision")
    try:
        source = load(source_folder / "source_rope", 0.001)
        result.update(source=source.report, decision=outcome(source.report))
    except (ArithmeticError, ValueError, OSError) as e:
        result.update(failure=str(e)[:140], decision={"passed": False})
        dump(checkpoint, result)
        dump(dest, result)
        raise
    result["reconstruction"] = {
        "cpu_s": process_time() - start[0],
        "wall_s": perf_counter() - start[1],
    }
    dump(checkpoint, result)
    result["geometry_sha256"] = digest(checkpoint)
    print("Source-only check", result["decision"], flush=True)
    start = process_time(), perf_counter()
    target = load(source_folder / "target_rope", 0.001)
    result["development"] = target.report
    result["goal_reconstruction"] = {
        "cpu_s": process_time() - start[0],
        "wall_s": perf_counter() - start[1],
    }
    start = process_time(), perf_counter()
    doc, d = scene(source, target)
    write_new(run / "reach.world.json", doc)
    for name in ("axis", "ray_shift", "surface", "recentered"):
        w, _ = scene(source, choice=name)
        write_new(run / f"{name}.world.json", w)
    decision = d["decision"]
    result["planning"] = {
        key: {k: v for k, v in decision[key].items() if k in ("max_mm", "member_mm")}
        for key in ("hold", "direct", "searched")
    }
    result["planning"].update(
        actions=decision["actions"],
        checks=decision["checks"],
        cpu_s=process_time() - start[0],
        wall_s=perf_counter() - start[1],
    )
    dump(dest, result)
    print("Geometry", result["decision"])
    print("Simulation", result["planning"])
    print("Local comparison", run / "reach.world.json")


if __name__ == "__main__":
    main()
