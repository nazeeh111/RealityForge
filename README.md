# RealityForge

Turn a tracked cable into an editable experiment. Import a straight cable or branching harness, reconstruct its centerline, compare physical explanations, and replay a new grip motion. The lab runs locally on a CPU.

**[Download the standalone lab](https://raw.githubusercontent.com/nazeeh111/RealityForge/main/RealityForge.html)** and open the saved HTML in a recent browser with WebAssembly. You can also open `RealityForge.html` from a clone. The example, simulator, planner and fonts are embedded. No installation, remote inference or account is needed for the example.

![Simulation of a two-grip harness. Teal is the prediction and amber is the synthetic reference.](docs/scene.png)

*The example is synthetic. Its reference uses finer mechanics with different coefficients. The gripper shapes and connecting tubes are illustrations.*

**The clearest gain came from where we measured.** On 294 additional motions of 11 familiar specimens, cycling one delayed 3D reading among several markers lowered mean position error at points never sampled after initialization from 7.35 to 3.83 mm. All 11 specimens improved against the best fixed sensor site, history and model per specimen in hindsight. Sending all sites together less often gave 3.86 mm. The test subsampled recordings. It does not establish a hardware speedup or a general advantage of changing the physics. [See the comparison, costs and limitations](results/sweep).

In a [follow-up simulation](results/exploratory/channel), adding 3 mm of independent noise per coordinate raised that error to 7.45 mm. Accounting for the added noise during fitting reduced it to 6.07 mm. The adjustment slightly hurt at 1 mm. In a [matched stress test](results/exploratory/paired), cycling still helped at 3 mm and lost its advantage at 10 mm. Use `--sensor-sd-mm` only with a separate noise estimate.

**A change of grip exposed a different problem.** On 74 new trajectories of two familiar harnesses, using the loaded starting shape and carrying rotation between the grips reduced error beyond the first free span from 12.495 to 9.708 mm against the best of 69 registered rivals. This missed the prespecified 3 mm margin. In a separate comparison, changing only how branch rotation was carried reduced tip error from 27.25 to 14.91 mm. The [results](results/regrasp) include an overconfident shape prior and a one-bit camera planner that did worse than nominal timing.

## Try an experiment

1. Press **Space** to play. Drag to orbit, shift-drag to pan and scroll to zoom. Pick a marker to compare its coordinates with the synchronized reference. Turn on **Error lines** or **Alternatives** to see which predictions disagree.
2. In **Model**, change a local rest length, make a branch harder to bend, or pin its tip. In **Action**, drag a grip, prescribe a pull or release it. Add an obstacle, change gravity and scrub back through the response. Edits rerun mechanics and disable the learned correction outside its calibration conditions.
3. In **Plan**, select P13 and compare moves. The lab ranks moves by the simulated final distance to a target. It can suggest one measurement, estimate its value and export a two-way decision if the sensor is biased. These choices assume a reset between trials. Only enter a result from a separate matched measurement.
4. In **Inspect**, schedule a camera trigger, compare the choice with the closest observed frame, and check minimum clearance.
5. Use **Export** for a replayable world, grip paths, forecast CSV or local session. A session contains the observations. A world contains two initial poses and the imposed trajectories. Both can contain sensitive information.

For a moved grip, try **Open → Change a harness grip**. Switch between the twelve inferred starting shapes, take one extra coordinate, or compare how branch orientation changes the tip. Violet arcs show the effect of unmeasured roll. The [loaded-shape guide](docs/loaded.md) covers real captures with incomplete starting data. Run `make -f native/beam.mk` and `python3 -m scripts.loaded_lab` to build two private replays of one of the reserved interactions.

Try **Open → Reach a target shape** for two synthetic depth reconstructions. In **Plan**, change the grip displacement limit and compare 50 or fewer paths. Turn on the violet static fit to see what the geometry alone allows. The [geometry check](docs/shape-planning.md) can be verified independently. Use [your own aligned depth and mask](docs/depth.md) for a real static pose. Treat every inferred centerline and simulated response as a hypothesis.

With one 3D reading per frame, try **Open → Cycle between markers**. Switch between **Grips only** and **Cycle**. The violet ring shows the last sample received. Export the program, open it and attach the separate measurement log. The [frame-by-frame C++ receiver](docs/cycle.md) can run without any future grip commands or observations in its model file.

To test an extra observation, choose **Open → Choose a tracking point**. Toggle the two estimates for the same synthetic motion and inspect the held-out calibration errors at possible sensor locations. The [instrument guide](docs/observer.md) shows how to repeat the experiment on your own double fork.

For recorded force and moment measurements, open `web/bench/index.html` for a synthetic demonstration or run `python3 -m scripts.force_lab` for a private 15 g trial. The [sensor bench](docs/bench.md) can show two competing fits, suggest another measurement, replay it and export a model for changed angle programs. It models one transducer on a cable-driven joint. It does not recover the joint’s shape.

## Score a real recording

Use Python 3.11 or 3.12, NumPy, Git, Make and a C++17 compiler on macOS or Linux. Check the upstream terms before fetching data. Start in the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make test
python3 -m scripts.real_lab
```

The smoke test fetches a pinned [DEFORM](https://github.com/roahmlab/DEFORM) checkout, reconstructs DLO2 from eight calibration motions and predicts one held-out interaction. Expect about **15.07 mm** average free-marker error over 498 steps for this specific clip. Open **`work/real-lab/RealityForge-DLO2.html`** for private playback. The command also saves a prediction CSV, a recording session and an independent check of the score and camera frame. It checks four shortened action prefixes for agreement. Keep this folder local. For a local server use `python3 -m forge.serve --study work/real-lab` on a trusted device.

For the interleaved sensor comparison use `python3 -m scripts.one_scan`. It reconstructs the same specimen on another held-out motion. Open `work/one-scan/RealityForge-Cycle.html` to compare grips alone with a stream of 497 delayed readings. Expect **3.20 mm** on the five other points. This score uses a different information budget, marker set and trial from the first example.

You can also open a [metric CSV](docs/capture.md) directly. Specify the coordinate units, list each chain of markers, and choose which marker positions drive the experiment. Use [stereo capture](docs/capture.md), [calibration and MuJoCo export](docs/exports.md), or [support identification](docs/supports.md) for more control. An independent lab can use the [prospective validation protocol](docs/validation.md) to separate the observation holder from the forecaster.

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

### What changed under other conditions?

| Test | What happened |
|---|---|
| [Tracked rope and wire](docs/markerless.md) | Across 325 windows, the prespecified transfer model scored 24.68 mm. A simpler model averaging two grip assumptions had the lowest mean at 18.60 mm. |
| [Reserved wire motions](results/replication) | That earlier winner ranked 13th of 82 on the next 44 windows. Fixing the tangent gave 23.06 mm against 24.07 mm for the mixture. These windows can share a specimen. |
| [Hidden supports in MuJoCo](docs/fixture.md) | Across 12 simulated specimens, choosing the fixture cut error from 10.59 to 9.01 mm. The gain missed the 3 mm threshold. Keeping all obstacles and moving unused ones away reproduced the same trajectories. |
| [Action choice](results/fixture/summary.json) | A guarded measurement policy cost 5.06 mm in excess target distance against 3.71 mm without a measurement. Simulated model errors often exceeded the assumed bounds. Treat probe recommendations as experiments. |
| [One extra sensor](results/branches) | On 90 primary double-fork tracks the delayed reading cut position error from 21.99 to 19.94 mm. The 100 ms motion error increased, and one broken graph invalidated a pass. |
| [Two rope snapshots](docs/shape-planning.md) | The single-view fit lowered median surface discrepancy by 0.485 mm but missed more visible rays. In simulation, a 138.85 mm goal gap remained. The second snapshot supplies a target only. |
| [Forces on a cable-driven joint](results/tendon) | Eight heavier-load trials used the same nominal waveform up to phase. Fitting each sensor channel separately scored 26.79 mN against 26.80 mN for partial sharing. Active timing lost to uniform readings. |

The [interleaved sensor test](results/sweep) passed its scheduling criteria. No comparison established the proposed advantage of revising the representation. The [error decomposition](results/exploratory/diagnostics.json) examines why the rankings changed. See the [release and compute audit](docs/audit.md), [independent review findings and fixes](docs/review.md) and [reproduction guide](docs/reproduce.md). Run `python3 -m scripts.check_tables` to recompute the nine studies’ decisions from the included numbers with NumPy alone.

Inspect the [split](docs/split.md), [protocol](docs/protocol.md), [decision](results/recorded/decision.json), [object scores](results/recorded/objects.csv), [all trials](results/recorded/sequences.csv) and [simulation results](results/simulation). The first simulated stress test changed radius by mistake. Its output is archived as invalid. The corrected friction study is exploratory.

## Source and terms

The [C++ solver](native/solver.cpp) runs natively and in WebAssembly. The [Blood decision kernel](native/decision/risk.blood) ranks actions and nominal binary probes. Python handles capture, identification and benchmarks. The [editor](web) also implements the bounded-bias decision rule. Optional comparisons use PyTorch. The project does not need a GPU or a generative service.

Original code is [MIT licensed](LICENSE). IBM Plex fonts retain the [Open Font License](web/fonts/OFL.txt). See [compiler notices](web/licenses) for the Blood runtime. The [DEFORM](https://github.com/roahmlab/DEFORM), [DEFT](https://github.com/roahmlab/DEFT), [CD-CJME](https://github.com/Li71226006/CD-CJME), [PhysTwin-MPC](https://github.com/Jianghanxiao/PhysTwin-MPC) and [TrackDeform3D](https://github.com/roahmlab/trackDeform3D-core-tracking) recordings, models and code remain with their respective owners. No general redistribution license was found in those repositories at the studied revisions. This project distributes original code, synthetic examples and evaluation statistics. Keep recordings, fitted worlds and checkpoints in the ignored `work/` folder.
