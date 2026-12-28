"""Reproduce the separate per-object upper-resource reference."""

from time import process_time, perf_counter
from .deft import setup, predict
from .io import inputs, save, dump, digest, read


def run(input_dir, destination, name, repo, minimal=False):
    import torch

    if not name.startswith("B"):
        raise ValueError("No published DEFT model for a single chain")
    _, _, probes = inputs(input_dir)
    files, info = {}, {}
    for grip in sorted({i["grip"] for i, t in probes}):
        records = [(i, t) for i, t in probes if i["grip"] == grip]
        receipt = destination / (grip + ".json")
        if receipt.exists():
            prev = read(receipt)
            if prev["input"] == digest(input_dir / "index.json") and all(
                (destination / (k + ".npz")).exists()
                and digest(destination / (k + ".npz")) == v
                for k, v in prev["files"].items()
            ):
                files.update(prev["files"])
                info[grip] = prev["cost"]
                print(name, grip, "verified prior batch", flush=True)
                continue
            raise ValueError(
                "Reference results changed. Inspect the interrupted batch."
            )
        # The published solver uses a tensor batch. Group identical layouts
        # and never send measured free states to the simulator.
        start = perf_counter(), process_time()
        engine = setup(repo, name, grip == "middle", len(records), minimal)
        elapsed = perf_counter() - start[0], process_time() - start[1]
        print(name, grip, len(records), "inputs loaded", flush=True)
        start = perf_counter(), process_time()
        forecasts = predict(engine, [t for _, t in records])
        cost = dict(
            load_s=elapsed[0],
            load_cpu_s=elapsed[1],
            batch=len(records),
            wall_s=perf_counter() - start[0],
            cpu_s=process_time() - start[1],
        )
        batch = {}
        for (i, t), x in zip(records, forecasts):
            path = destination / (i["id"] + ".npz")
            save(path, deft=x)
            batch[i["id"]] = digest(path)
        dump(
            receipt,
            dict(input=digest(input_dir / "index.json"), cost=cost, files=batch),
        )
        files.update(batch)
        info[grip] = cost
        print(name, grip, cost, flush=True)
    dump(
        destination / "predictions.json",
        dict(
            object=name,
            inputs=digest(input_dir / "index.json"),
            files=files,
            costs=info,
            torch=str(torch.__version__),
            minimal=minimal,
            checkpoint="wo_residual" if name == "BDLO6" else "full_model",
        ),
    )


def solo(input_dir, destination, name, repo, minimal=False):
    """The first complete clip for each layout, isolated from batch effects."""
    import torch

    _, _, probes = inputs(input_dir)
    for grip in sorted({i["grip"] for i, t in probes}):
        i, t = next((i, t) for i, t in probes if i["grip"] == grip)
        file = destination / (i["id"] + ".npz")
        receipt = destination / (grip + ".json")
        stamp = digest(input_dir / "index.json")
        if receipt.exists():
            old = read(receipt)
            if old["input"] == stamp and old["sha256"] == digest(file):
                print(name, grip, "verified prior isolated prediction", flush=True)
                continue
            raise ValueError("Stale isolated forecast")
        start = perf_counter(), process_time()
        engine = setup(repo, name, grip == "middle", 1, minimal)
        y = predict(engine, [t])[0]
        cost = dict(wall_s=perf_counter() - start[0], cpu_s=process_time() - start[1])
        save(file, deft=y)
        dump(
            receipt,
            dict(
                object=name,
                grip=grip,
                id=i["id"],
                sha256=digest(file),
                input=stamp,
                cost=cost,
                torch=str(torch.__version__),
            ),
        )
        print(name, grip, cost, flush=True)
