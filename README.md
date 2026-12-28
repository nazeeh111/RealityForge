# RealityForge

Turn a tracked cable into an editable experiment. Import a straight cable or branching harness, reconstruct its centerline, compare physical explanations, and replay a new grip motion. The lab runs locally on a CPU.

**[Download the standalone lab](https://raw.githubusercontent.com/nazeeh111/RealityForge/main/RealityForge.html)** and open the saved HTML in a recent browser with WebAssembly. You can also open `RealityForge.html` from a clone. The example, simulator, planner and fonts are embedded. No installation, remote inference or account is needed for the example.

![Simulation of a two-grip harness. Teal is the prediction and amber is the synthetic reference.](docs/scene.png)

*The example is synthetic. Its reference uses finer mechanics with different coefficients. The gripper shapes and connecting tubes are illustrations.*

## Try an experiment

1. Press **Space** to play. Drag to orbit, shift-drag to pan and scroll to zoom. Pick a marker to compare its coordinates with the synchronized reference. Turn on **Error lines** or **Alternatives** to see which predictions disagree.
2. In **Model**, change a local rest length, make a branch harder to bend, or pin its tip. In **Action**, drag a grip, prescribe a pull or release it. Add an obstacle, change gravity and scrub back through the response. Edits rerun mechanics and disable the learned correction outside its calibration conditions.
3. In **Plan**, select P13 and compare moves. The lab ranks moves by the simulated final distance to a target. It can suggest one measurement, estimate its value and export a two-way decision if the sensor is biased. These choices assume a reset between trials. Only enter a result from a separate matched measurement.
4. In **Inspect**, schedule a camera trigger, compare the choice with the closest observed frame, and check minimum clearance.
5. Use **Export** for a replayable world, grip paths, forecast CSV or local session. A session contains the observations. A world contains two initial poses and the imposed trajectories. Both can contain sensitive information.

## Score a real recording

Use Python 3.11 or 3.12, NumPy, Git, Make and a C++17 compiler on macOS or Linux. Check the upstream terms before fetching data. Start in the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make test
python3 -m benchmarks.run smoke --run work/smoke
python3 -m forge.lab study work/smoke --out work/recording.json
```

The smoke test fetches a pinned [DEFORM](https://github.com/roahmlab/DEFORM) checkout, reconstructs DLO2 from eight calibration motions and predicts one held-out interaction. Expect about **15.07 mm** average free-marker error over 498 steps for this specific clip. Open `work/recording.json` in the lab via **Open → Open a local file**. For a local server use `python3 -m forge.serve --study work/smoke` on a trusted device.

For your own data, see [stereo and metric capture](docs/capture.md) and [worlds, sessions and MuJoCo](docs/exports.md). A single capture gives uncalibrated alternatives. Fit separate calibration trials to refine them.

## What did better?

The [precommitted comparison](https://github.com/nazeeh111/RealityForge/commit/9a943c5d43c621afa1f03bb57a0f00f099342af6) tested 139 end-grasp sequences on seven held-out objects and 30 changed-grasp sequences on two of them. Each method received two initial poses and the recorded grip positions through each predicted step. All distances below average over free markers, time, clips within each object, then objects equally.

| End-grasp predictor | Mean error |
|---|---:|
| Fixed graph, straight rest | 32.70 mm |
| Fixed graph, inferred preload | 30.09 mm |
| Revised mechanics | 23.70 mm |
| Causal temporal convolution | 26.18 mm |
| Fixed graph with inferred preload and learned correction | **12.70 mm** |
| Revised mechanics with learned correction | 13.06 mm |

Changing the representation helped mechanics alone on all seven objects. **The revised hybrid missed the success criteria.** It beat the strongest fixed hybrid on two objects. Moving a grip gave 51.39 mm for the revised hybrid, worse than a rigid transport heuristic. This is a conditional motion benchmark. Grip paths can reflect cable forces. The data do not establish collision accuracy, unique material parameters or the consequences of an unrecorded robot command.

The [endpoint transfer test](docs/markerless.md) uses two starts and only two driven points in a separate markerless corpus. See the [independent review findings and fixes](docs/review.md).

Inspect the [split](docs/split.md), [protocol](docs/protocol.md), [decision](results/recorded/decision.json), [object scores](results/recorded/objects.csv), [all trials](results/recorded/sequences.csv) and [simulation results](results/simulation). The first simulated stress test changed radius by mistake. Its output is archived as invalid. The corrected friction study is exploratory.

## Source and terms

The [C++ solver](native/solver.cpp) runs natively and in WebAssembly. The [Blood decision kernel](native/decision/risk.blood) ranks actions and nominal binary probes. Python handles capture, identification and benchmarks. The [editor](web) also implements the bounded-bias decision rule. Optional comparisons use PyTorch. The project does not need a GPU or a generative service.

Original code is [MIT licensed](LICENSE). IBM Plex fonts retain the [Open Font License](web/fonts/OFL.txt). See [compiler notices](web/licenses) for the Blood runtime. The [DEFORM](https://github.com/roahmlab/DEFORM) and [DEFT](https://github.com/roahmlab/DEFT) recordings, models and code remain with their respective owners. Neither upstream repository at the studied revision gives a general redistribution license. This project distributes original code, a synthetic example and evaluation statistics. Keep recordings, fitted worlds and checkpoints in the ignored `work/` folder.
