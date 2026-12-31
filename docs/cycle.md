# Follow a cable with one XYZ reading per tick

The operator knows two initial poses and four grip marker positions at each step. One extra channel reports an XYZ point from the previous frame. It cycles through three trunk markers and one interior marker per side branch. The fit estimates the motion of the **remaining** points. This is a conditional estimate on an instrumented cable. It does not predict responses to new motor commands, contact forces or slip.

## Try it without a recording

Open `RealityForge.html` in a WebAssembly browser. Choose **Open → Cycle between markers**. The synthetic example uses eight calibration motions and a ninth for comparison. In **Model** alternate between **Grips only** and **Cycle**. The violet ring marks the most recent reported point at its prior position. The complete amber reference is visible during evaluation. Every site the sensor can visit stays out of both error curves.

1. Under **Export**, save **Sensor program** and **One-channel sensor log** separately. The former retains calibration, the two initial poses and all imposed grip paths. The log holds only the readings. Keep both private, as well as any full sessions.
2. Open the program JSON by itself. Choose **Attach sensor log** and select the matching CSV. The lab replays the updated estimate without loading a full observed trajectory. The timeline reports displacement. A prediction error requires independent comparison data.
3. Switch to **Inspect** for the camera trigger. A retrospective best time would require future readings. The first-hit rule can run from the current estimate. A missed threshold falls back to the final tick.
4. Editing returns to mechanical simulation. The packet stream belongs to the original action only. Undo or reset to recover the observed comparison.

The 3D view is illustrative. A marker can move away from its last observed location before the report arrives. Shadows and grip icons are drawing conventions. No release of control to hardware is supported.

## When readings arrive late or go missing

Choose **Model → Try a sensor outage** to interrupt a synthetic stream for half a second. To estimate from an incomplete external log, use [the timed CSV workflow](delivery.md) and fit with `--with-gaps`. That mode distinguishes the frame when the point was captured from the frame when it reached the estimator. The strict receiver below still requires every scheduled packet.

## Fit a program on your own captures

Use the [metric capture workflow](capture.md) and a stable assignment of marker IDs. Use 100 Hz, metres, gravity along negative Z, 10–36 total points, a trunk of at least ten points and zero to three branches directly on the trunk. Each branch needs a junction and at least two added points. Number the trunk first, list each branch from its attachment, and impose the first and last pairs on the trunk. An illustrative 12-point capture with no branches has `grips` equal to `[0,1,10,11]`. Keep the same topology, IDs, sample period and grip layout throughout. Use 50–1,200 samples per trial for the importer.

For a generated hands-on example run the following from the checkout with NumPy and a C++17 toolchain. Use a fresh output directory. The helper writes the eight calibration captures, ninth take, program, schedule and example readings.

```sh
make
python3 -m scripts.scan_example --out work/scan-demo
python3 -m forge.scan replay work/scan-demo/program.json \
  --sensor work/scan-demo/stream.csv --out work/scan-demo/check.csv
node tests/scan.cjs work/scan-demo/view.json work/scan-demo/check.csv
```

To fit on other takes, replace the files below. The example uses a capture retrospectively. For a sequestered trial, give the predictor a `realityforge.world/1` with just the two starting poses and masked drive in `trial`, or use the streaming initializer below. Do not send the full test capture to the predictor.

```sh
python3 -m forge.scan fit work/scan-demo/take-8.json \
  --calibrate work/scan-demo/take-0.json work/scan-demo/take-1.json \
              work/scan-demo/take-2.json work/scan-demo/take-3.json \
              work/scan-demo/take-4.json work/scan-demo/take-5.json \
              work/scan-demo/take-6.json work/scan-demo/take-7.json \
  --out work/test-fit.json
python3 -m forge.scan schedule work/test-fit.json --out work/readings.csv
python3 -m forge.scan replay work/test-fit.json --out work/anchors.csv
```

The default family is revision. Select `--base preload` for the matched fixed graph. The complete schedule CSV has header `frame,id,x,y,z`. The first reading is made at tick 2 and reaches tick 3. For a 500-sample input the last one is made at tick 498. Record only the specified point in each row of `work/readings.csv`. Frames and IDs are zero-based. No other measurement is needed during inference. Empty, duplicate, missing and misordered rows are rejected. Check units, coordinate registration, time alignment and identity independently. Well-formed rows from the wrong take can still be wrong.

```sh
python3 -m forge.scan replay work/test-fit.json --sensor work/readings.csv \
   --out work/conditional.csv
```

After committing the forecasts an evaluator can run `python3 -m forge.scan pair work/test-fit.json work/scan-demo/take-8.json --out work/check.json` for a **retrospective** comparison. This command extracts the ideal stream from the full comparison capture. It is inappropriate for measuring latency, noise or packet loss of another instrument. To evaluate a separate sensor use its actual transmitted log and the separately saved prediction CSV. Retain the full reference for the custodian only.

## Score a separately logged measurement

Save the program and schedule before the trial. Collect synchronized measurements with another instrument. Use its CSV as the `--sensor` log when predicting. The evaluator can verify a previously committed output with the following command. Here the command uses a generated example for both instruments. In a blinded study exchange the expected forecast hash through a separate, timestamped channel **before** releasing the reference.

```sh
FORECAST_SHA=$(shasum -a 256 work/scan-demo/check.csv | cut -d' ' -f1)
python3 -m forge.check_scan --program work/scan-demo/program.json \
  --forecast work/scan-demo/check.csv --forecast-hash "$FORECAST_SHA" \
  --sensor work/scan-demo/stream.csv --reference work/scan-demo/take-8.json \
  --out work/comparison.json --overlay work/overlay.json
```

The comparator checks all timestamps, marker order, imposed paths, starting poses and stream addresses. It recomputes the submitted trajectory using the program and the actual log before scoring it. The supplied reference must use the **same** starts and boundary measurements as the submitted program. Its other coordinates can come from a separate registered measurement. The score reports the difference between the sensor readings and the reference at the matching times and excludes every sensor location from the trajectory errors. The optional overlay lets the lab compare the measured log and predictions with the recorded trajectory. Physical instrument independence, provenance and synchronization cannot be established by matching hashes.

## C++ receiver with no later actions in the model file

Compile with `make -f native/stream.mk`. The receiver has no third-party dependencies beyond the C++17 standard library and the supplied mechanics source. It reads one frame, emits and flushes one prediction, then reads again. The model retains two starting poses, fitted numeric parameters, addressing and topology. It omits all subsequent grip positions, observation samples, clip names, original tracking metadata and target labels. The filter uses a 121-tick history. It does not feed a learned correction back into the mechanical integration.

```sh
make -f native/stream.mk
python3 -m forge.stream compile work/scan-demo/program.json --out work/wire.rfs
python3 -m forge.stream frames work/scan-demo/program.json \
  --sensor work/scan-demo/stream.csv --out work/wire.txt
build/stream work/wire.rfs <work/wire.txt >work/result.csv
python3 -m scripts.stream_check work/scan-demo/view.json
```

The frames command is a log converter for reproduction. A live process can write those lines to the receiver's standard input. The first two poses are printed immediately. Use the **four grip points in the order of the model's control IDs**. Starting with frame 2, write the integer tick followed by 12 whitespace-separated numbers giving each grip's XYZ in metres. From frame 3 append the previous tick, the addressed marker ID and its XYZ. Frame 2 has 13 fields. Later frames have 18. For grip-only forecasting, omit the readings and run `build/stream work/wire.rfs --open`. Do not mix the two modes. Output includes a header, seconds, and every predicted XYZ in point ID order.

For example, export a two-pose document, replace it with a real two-pose sample and compile with only the eight earlier calibration recordings. The illustrated file layout uses `format` equal to `realityforge.start/1`, `units` equal to `m`, `up` equal to `z`, `dt` equal to 0.01 and only `chains`, `grips` and `start` in addition. An unexpected field stops initialization.

```sh
python3 -m forge.stream prefix work/scan-demo/program.json --out work/start.json
python3 -m forge.stream init work/start.json \
  --calibrate work/scan-demo/take-0.json work/scan-demo/take-1.json \
              work/scan-demo/take-2.json work/scan-demo/take-3.json \
              work/scan-demo/take-4.json work/scan-demo/take-5.json \
              work/scan-demo/take-6.json work/scan-demo/take-7.json \
  --out work/start.rfs
cmp work/start.rfs work/wire.rfs
```

Only the ordered four-point layout and one substep are supported by this receiver. It rejects a degenerate horizontal endpoint direction, malformed or out-of-sequence frames, unrecognized sensor addresses and nonfinite positions. Missing or excess measurements stop the replay. Unexpected end of input cannot be detected without an external horizon. Check the exit code, expected frame count and timestamps before using the results. The parser allows ticks through 19,999. The registered tests cover 500 samples only. A 10 ms clock convention does not imply hard real-time performance.

## Optional calibration for noisy readings

The registered rule has no added noise setting. If independent stationary measurements support an added standard deviation per coordinate, `forge.scan fit` and `forge.stream init` accept `--sensor-sd-mm 3` for an assumed 3 mm per axis. This changes the fitted coefficients. Preserve the choice with the program and test it on new motions. Use the same value when rebuilding from the two starting poses. The model assumes independent, mean-zero errors. Calibration drift, clock errors, correlated readings and grip errors fall outside that assumption.

A [post hoc simulation with added noise](../results/exploratory/channel) found that this adjustment reduced mean position error from 7.45 to 6.07 mm at 3 mm injected noise. At 1 mm it slightly worsened the mean. Leave it off when reproducing the original study.

## Check a private study replay

After the [frozen comparison](sweep.md) has been fully scored, choose a case. The following commands recalibrate the declared base, compare the saved prediction on unsensed points and make a portable HTML session for local review.

```sh
python3 -m forge.scan study --object DLO2 --clip 000 --out work/sweep.json
python3 scripts/bundle.py --session work/sweep.json --out work/scan.html
python3 -m scripts.stream_check work/sweep.json
```

The [pipe test](../scripts/stream_check.py) compares native batch forecasts with the C++ receiver while withholding each next line until it gets the preceding reply. In local development runs on two **previously scored** motions, the 500-sample grip-only and cycling trajectories agreed within $2\times10^{-15}$ m. The median cycling round trips were about 0.096 and 0.176 ms, but the largest were about 293 and 196 ms on a shared machine. These are software timings, excluding sensing, transport to hardware and physical tracking.

### Estimate sensor variation from an independent stationary hold

Collect a separate stationary XYZ trace in the same frame and mounting, with the same measurement settings. Do not include the evaluation trajectory. For `python3 -m forge.readout work/stationary.csv` use a header of `x_m,y_m,z_m` and one row in metres per reading. The command reports a pooled per-axis standard deviation in mm, all three component deviations and the difference in means between the two halves. It subtracts a separate sample mean on each axis and divides the sum of squared deviations by three times the number of rows minus three.

The result is **total** variability in the hold. Supply it as `--sensor-sd-mm` only when the added channel dominates that variability. Motion of the reference, automatic smoothing, drift, latency and shared errors in both systems break the noise assumptions. Use a physically independent reference or repeated colocated measurements to quantify those effects. Keep the unadjusted calibration as a control.
