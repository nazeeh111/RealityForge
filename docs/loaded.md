# When the grip moves along a cable

Open `RealityForge.html` and choose **Open → Change a harness grip**. The example is generated. One near grip holds an interior marker and another drives the far pair. The solver works from the loaded shape at frame 1. Its reference lengths and bending field are estimates. It cannot measure forces, infer depth from appearance or model a release, wall impact or dynamic lag.

## Try it

1. In **Model**, switch from roll between grips to local tangent only. The trunk stays the same but the tips move. The thin violet arcs show how the tips move under the displayed additional roll assumption. The two ends of each arc can be reached by changing both endpoint rolls together. The arcs exclude all error in the underlying trunk and arm geometry. They are not confidence intervals.
2. Select the violet diamond at P6. Switch among the twelve inferred starts and the mean. The hidden location stays flagged as generated. Try the simulated coordinate or supply the dot product of the sample-1 position in millimetres with the displayed unit vector. The update uses an assumed 2 mm error SD. The [recorded experiment](../results/regrasp) found that this uncertainty model was too narrow. Use it to compare hypotheses.
3. Change a preferred length between the grips, the relative stretch or socket penalty, or the near-grip offset. The trajectory is recomputed. Length penalties can still leave strain. A changed path disables recorded errors. A fit or parameter change on the original drive gives a descriptive comparison.
4. Choose a side point, open **Plan**, and compare 21 translations from reset. The ranking minimizes worst final distance over one assumed roll arc. The preview filters out degenerate solutions and configurations with over 15% peak absolute end-pose strain. This check does not certify a feasible path. The model has no collision test, actuator limits or tension measurements.
5. In **Inspect**, design a camera measurement and try the two possible readings. This uses a known input program and one optional comparison at the tick before the camera window. **Prefer nominal timing on the evidence available.** The proposed robust bound failed on 43 of 74 recorded trials. See [the calculation and test](roll.md).

A complete metric capture with a compatible layout also offers **Use the loaded starting shape**. To explore gravity, obstacles or releasing the cable, reopen the original capture in the dynamics editor. A loaded-start program models a fixed set of three imposed points.

## Run a published motion

From the repository root with Python, NumPy, Git, Make and a C++17 compiler installed, review [source terms](audit.md) and run

```sh
make -f native/beam.mk
python3 -m scripts.loaded_lab
```

Open `work/loaded-lab/RealityForge-Loaded.html` for BDLO1 motion 000. Its free-marker average is 11.41 mm. The main display uses the 13.30 mm downstream score, excluding the short tail and the adjacent point. `RealityForge-Paired.html` repeats the trial with P6 hidden in both starting frames. The command verifies the registered scores and four camera choices. Use `--object BDLO3 --clip 0 --out work/loaded-other` for the other specimen. No PyTorch or external checkpoint is required for this individual replay.

```sh
python3 -m forge.loaded replay work/loaded-lab/loaded.json --out work/replay-loaded.csv
python3 -m forge.loaded camera work/loaded-lab/loaded.json --out work/camera-test.json
python3 -m forge.loaded choose work/camera-test.json --rule nominal
python3 -m forge.loaded choose work/camera-test.json --rule optimized --answer high
```

The last command is a hypothetical branch choice. In an experiment the bit must come from the named point, time, axis and threshold. The JSON stores a unit axis $v$, forecast origin $o$ in metres and threshold $q$ in mm. Choose high when $1000 v^\top (p-o)>q$, where $p$ is the measured position in metres. The program needs no reference trajectory.

## Import your own observations

Keep the trunk numbered from 0 in order, with 5–32 trunk points and at most 64 in total. List each branch with its trunk root first. Attach strictly between the near pin and the first point of the far pair. The near pin must leave a free point before the far pair. Number the three drivers in increasing order. Use constant timing and a common metric frame with Z up. General [capture instructions](capture.md) cover stereo and complete CSV files.

For a blind experiment, create this layout in `work/layout.json`. The example has an eight-point trunk, one side branch and a free short tail.

```json
{"label":"Trial","chains":[[0,1,2,3,4,5,6,7],[4,8,9]],"grips":[2,6,7],"units":"mm","up":"z"}
```

Provide a CSV with `time_s` followed by `0.x,0.y,0.z,1.x,1.y,1.z,…` through the last point. The first two rows require all XYZ values except an optional free non-endpoint marker missing in both rows. Leave all three fields of that marker empty. After row two supply only the three grips and leave the other cells blank. The importer rejects future interior values. To inspect a correctly shaped template on a different layout, run

```sh
python3 -m forge.boundary export web/beam.json --out work/template
python3 -m forge.boundary build work/template/layout.json work/template/samples.csv --out work/partial.json
```

A complete start produces a portable program. A missing start produces a `realityforge.missing/1` input. For that case supply complete calibration captures of the same labelled specimen at the same frame interval. Separate the reference from these files. The original study uses eight end-grasp motions and a single new action.

```sh
python3 -m forge.loaded complete work/partial.json --calibration work/calibration/*.json --out work/initial.json
python3 -m forge.loaded update work/initial.json --mm 224 --out work/updated.json
python3 -m forge.loaded replay work/updated.json --out work/prediction.csv
python3 -m forge.loaded compare work/updated.json --capture work/actual.capture.json --out work/session.json
```

Replace the illustrative 224 with the physical projection at frame 1, or skip the update. Calibration must be separate from this test. Freeze predictions before opening the actual recording. The comparison checks topology, clock, visible starting positions and every imposed position. Save the output as a private session. A portable program contains starting poses, drive paths, assumptions and optional completion information. A camera policy contains a target, axis, predicted position and conditional times. These can also be sensitive. No command uploads them.
