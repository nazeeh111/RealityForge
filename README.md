# RealityForge

A local physics lab for straight and branching cables. This revision pins the first experiment before accessing evaluation trajectories. The public [DEFORM](https://github.com/roahmlab/DEFORM) and [DEFT](https://github.com/roahmlab/DEFT) recordings are fetched separately and stay outside Git.

## Run the reference workflow

Use Python 3.11 or 3.12 with NumPy, a C++17 compiler, Git and Make. The optional TCN and DEFT comparisons require PyTorch. Run from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make test
python3 -m benchmarks.run smoke --run work/smoke
```

This fetches a pinned recording collection, reconstructs DLO2 from eight calibration motions and scores one reserved 498-step forecast of its free markers under the recorded grip paths. The command saves a portable model, actions and score in the private working directory. It does not publish a recording.

Read the [capture guide](docs/capture.md), [partition](docs/split.md) and [test protocol](docs/protocol.md). Predicted contact is approximate. Neither material identity, forces nor performance on a robot follow from this experiment.

The original software is released under the MIT license. The studies, their checkpoints and other third-party components retain their upstream terms.
