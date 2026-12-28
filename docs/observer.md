# Where should the next marker go?

In the standalone lab choose **Open → Choose a tracking point**. This example is generated with the cable solver. It has two forks and a different motion from each of the eight calibration motions. Its free markers include independent simulated position noise. The sensor shares the observation process with the other tracked points.

In **Model**, switch between **Anchors** and **With P24** at the same time cursor. The first estimate uses the two starting poses and the two recorded anchor paths. The second also reads the XYZ position of P24 with a one-frame delay. No signal enters until after the two starting frames. The reported mean uses the 19 original interior landmarks in both cases. Every fork and tip is excluded, even for the first estimate. This is a comparison of available information. It is possible for extra readings to make a forecast worse.

**Find P24** selects the point in the scene. **How was P24 chosen?** lists prediction losses on pairs of calibration motions held out from fitting. The location with the lowest mean was chosen before the new motion. One frame corresponds to about 33 ms. In **Inspect**, the first-hit camera decision can use the assisted curve online. The closest predicted frame over the full assisted trajectory is retrospective since later sensor measurements were needed.

Changing a constraint or pulling a grip switches the display to three separate editable mechanical hypotheses inferred from two poses. Their response can differ from the calibrated, saved curves. **Plan** uses those mechanical hypotheses. The saved estimates cover only the original actions. Reset the edits to revisit them. The sensor does not act as an extra grip.

## Fit a cable locally

This particular estimator assumes two forks in a tree, one or two free arms on each, four or five leaves in total, two measured anchor leaves on opposite sides and a 30 Hz clock. Define the trunk from anchor to anchor. Start each side arm at its existing branch root, ending at a free tip. Keep the same anchor ordering and physical identities across repeated captures. Verify scale, synchronization, direction of gravity and units with an independent reference. The relative order of similar-length arms can flip. The software cannot check material identity. Record and resolve ambiguous cases before using an estimate to direct a new experiment.

Use [the capture converter](capture.md) to make metric captures of 16–600 samples. Prepare eight separate disjoint calibration motions. Keep a ninth take for comparison. Everything that follows stays local. Fitted files, paths and logs may be sensitive.

```sh
make
python3 -m forge.observer fit --calibrate \
  work/a.json work/b.json work/c.json work/d.json \
  work/e.json work/f.json work/g.json work/h.json \
  --out work/observer-fit.json
python3 -m forge.observer pair --fit work/observer-fit.json \
  --capture work/ninth.json --out work/pair.json
```

Open `work/pair.json` in the lab. A shared block of 15 frames is rejected. Adjacent captures, warped or filtered copies, or a cable that has retained a bend from an earlier trial can still confound the comparison.

## Ask for the location before recording a new action

If you already have a portable world for a planned trial, use its two poses, layout and supplied boundary path. These commands use only the trial fields. The observer supplies its own model and calibration. Existing simulator settings in that world are ignored. A predicted motion driven by hypothetical anchor paths is a simulation.

```sh
python3 -m forge.observer advise --fit work/observer-fit.json --world work/planned.json
python3 -m forge.observer predict --fit work/observer-fit.json --world work/planned.json \
  --out work/open.csv
```

The reported point ID refers to the supplied trial, where the chosen fork or arm must be identifiable. To add a measurement, record the selected position in the same coordinates as the anchor trajectories. Supply a CSV with header `time_s,x_m,y_m,z_m`, zero-based time, uniform sampling, and every frame from 0 through the penultimate one. The first two readings must agree with the starting poses. The batch API checks the input shape, initial readings and clock. Internal indexing enforces the delay. This is a local estimator without a live device controller.

```sh
python3 -m forge.observer predict --fit work/observer-fit.json --world work/planned.json \
  --sensor work/reading.csv --out work/assisted.csv
```

## Portable paired replay

With either saved curve selected, choose **Export → Replayable observer**. This exports a compact numerical fit, starting poses and anchor paths. It excludes the readings and later free positions. **Selected sensor log** exports a separate private measurement file. Assuming the two downloads have been placed in `work/`, run

```sh
python3 -m forge.observer replay work/observer.json --out work/baseline.csv
python3 -m forge.observer replay work/observer.json --sensor work/reading.csv \
  --out work/instrumented.csv
```

For an editable physical member, choose a model in the dropdown before exporting a [mechanical simulator](exports.md). A simulator file does not grant permission to redistribute its inputs.

## Check the synthetic example

The steps below rebuild the nine synthetic takes, their fit and both saved estimates. The second command checks the scores and mask, changes the assumed bend response, tests an export, then writes an isolated fit and signal for native replay.

```sh
python3 -m scripts.observer_example --work work/demo --out work/demo-view.json
node tests/observer.cjs work/demo-view.json work/transfer
python3 -m forge.observer replay work/transfer/program.json \
  --sensor work/transfer/sensor.csv --out work/transfer/forecast.csv
```

The [recorded study](branches.md) uses a separate locked set of captures. After its two forecast stages have completed and the scorer has verified the data, you can open a paired case with

```sh
python3 -m forge.observer study --run work/branches --key branched_rope-2sec-000-000 \
  --out work/recorded-pair.json
```

Use only a fully verified local run. The ordinal anchor convention in that dataset is a proxy. The two initial poses and data-driven predictions cannot verify hidden grip mechanics.
