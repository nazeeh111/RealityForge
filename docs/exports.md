# Sessions and simulator exports

## Local model lifecycle

Use the [capture workflow](capture.md) to make a metric JSON capture. Open it directly in the lab for four lightweight hypotheses derived from the two starting poses. Their different bending rates, release assumptions and reference curvatures illustrate ambiguity. The Python command without calibration uses three different mechanical presets, including a subdivided centerline. For a learned correction collect at least three separate training takes. Keep the marker tree, grip layout and sampling period consistent across those takes. Reserve the comparison take. Under the study budget supply eight calibration files, in fit then selection order.

```sh
python3 -m forge.lab reconstruct work/reserved.json \
  --calibrate work/a.json work/b.json work/c.json work/d.json \
  --out work/comparison.json
```

Open the comparison JSON. Turn on **Alternatives** to see the uncorrected physical predictions and compare a single model to the corrected prediction. Fit weights compare candidates within this set. Two nearly equivalent candidates can share the same bias. Repeating a measurement or reusing the comparison as calibration changes what counts as a fair test. Make a fresh held-out take before claiming an improvement. Reconstruct with the additional calibration data under a new filename and preserve the original.

The lab accepts metric inputs of 3–96 exposed points, up to 3,000 frames or 150,000 exposed positions, and files under 32 MiB. Solver work, regression dimensions and latent subdivisions are bounded separately. For a large file use the native replay. A browser session is ephemeral unless you explicitly save it.

Use **Inspect → Compare a repeat** to [check a saved program against a new recording](repeat.md). The tool holds the fitted model fixed and compares four combinations of initial shape and grip travel.

## Native and WebAssembly

A `realityforge.world/1` document is numeric JSON with `units=m`, `up=z` and time in seconds. `trial.chains` is a tree of landmark IDs. Each later chain begins at an existing point. `start` is two XYZ poses. `observed` labels which of those positions were supplied. The driver stores an imposed flag followed by XYZ for every frame and landmark. A free point has four zeros. The orientation pair for learned features is `frame`. The mechanical material basis uses the trunk ends. Angles around the cable axis are unobserved.

`world.members` contains compiled mechanical alternatives and `weights` their normalized contributions. Each has one normalized mass per node, distance links, vector bends, scene settings and possibly latent starting poses. These [array layouts](../native/solver.cpp) are identical in both runtimes. The correction contains numeric regression weights and scales. Training-only data do not need to travel with this file. Learned corrections assume the training domain. Edit the original document in the UI to change the experiment, rather than manually patching model labels. The compiled arrays drive simulation.

```sh
python3 -m forge.lab replay work/smoke/quick/DLO2/000.world.json --out work/forecast.csv
node tests/kernel.cjs work/recording.json
```

The replay command returns the two input frames and the predicted suffix as a metric CSV. A world exported from the editor contains the chosen physical member or mixture, including changes to lengths, motion, obstacles and gravity. It lacks a free-marker recording. **Save local session** preserves the source document, view layers, current landmark, frame and edits for later review. Files remain local until shared. Imposed trajectories and even a pair of poses can be restricted.

## MuJoCo

This independent approximation exports one mechanical member to [MJCF](https://mujoco.readthedocs.io/en/3.1.6/XMLreference.html). Use a trusted local MuJoCo installation. Set `MUJOCO` to a distribution containing `include/mujoco/mujoco.h` and `lib/libmujoco` with the platform suffix. The player reads the two starts, interpolates the mocap keys, imposes the grips and rotates the vector rest bends every integration step. The XML alone loads a model and its keys. Ordinary playback in a generic viewer will not perform these updates.

```sh
python3 -m forge.mjcf web/example.json --out work/branch.xml
c++ -O3 -std=c++17 -I"$MUJOCO/include" -L"$MUJOCO/lib" \
  -Wl,-rpath,"$MUJOCO/lib" examples/mujoco/play.cpp -lmujoco -o build/play
build/play work/branch.xml > work/branch.csv
python3 -m scripts.mujoco_check web/example.json work/branch.csv
```

Lengths become spatial spring tendons. Three fixed tendons per bend implement its vector components. The default mass scale of 0.01 kg per unit is an assumption. Rates scale with mass. Elective `--member` is zero-based. A fixed imposed set is required. Contact is bead-based and the player excludes segment self-contact and learned corrections. Explicit spring forces, constraint enforcement and time integration differ from the native numerical scheme.

For an endpoint model, `--member 2` uses a generated tangent. Pass the same index to `scripts.mujoco_check`. The XML imposes the generated positions on the inner neighbors, and that check measures agreement at all four imposed points separately from the remaining free ones. The recorded comparison always scores both inner neighbors. An export of member 2 for markerless wire window `wire-000-002` gave a mean inter-simulator difference of 1.76 mm over the remaining points.

With MuJoCo 3.1.6, the first member of the 321-frame example and the 500-frame DLO2 trial 000 both replayed with initial poses and grips matching within a nanometre. Mean free-point distances between simulators were 4.18 and 22.94 mm, including the two starting frames. These are portability checks. Only the native replay preserves the calibrated numerical model.

## Inspect a camera decision

**Inspect** places a virtual camera target at the same coordinates used by the [recorded benchmark](protocol.md). Pick a free landmark or switch to the study marker. The blue cross marks the target and the timeline shows the chosen frame. The first schedule takes the entire predicted motion into account. A second rule triggers the first time the prediction is close enough. The recording is consulted only after each choice. Use the two frame buttons to inspect misses. If you change a motion or obstacle, only the forecast remains eligible for scheduling. A vertical crossing is a geometric warning. No physical barrier was measured or simulated by that warning.

## Add an independent reading

After **Plan → Compare moves**, export the measurement plan. Use its reset poses, frame rate, grip layout, action and zero-based readout frame. The plan is a simulation specification. There is no actuator controller. Return to the same initial condition before performing the later move. Confirm feasibility with your own fixture and load limits.

Convert the follow-up experiment with `forge.capture` and choose **Check follow-up capture** in the same plan. The tool compares the landmark tree and period, requires both starting poses within 6 mm per point, and checks each imposed point through the reading against the proposed path within 3 mm. If every model misses the measured coordinate by more than 6 mm, refit with the new capture. These are pragmatic tolerances. They cannot verify a reset of hidden stress or rule out changes in fixtures. The lab reports discrepancies and asks you to review the result. Accepting a measurement uses only the binary comparison with the planned threshold. Manual entries bypass all matching checks.

The ordinary probe assumes independent uniform noise within ±6 mm and exact model predictions. **Allow for sensor bias** exports a separate contingent policy accounting for up to ±12 mm of extra error in each world's reading. Neither policy allows error in its table of action losses. Loss of contact, slipping or an unmodeled support can make those costs unreliable. The policy can recommend skipping a probe. The value of time, equipment wear and reset error are outside the objective.

A saved session includes reading details and the cumulative weights. A digest helps detect an identical capture reused within that session. Session history cannot prevent data reuse outside it. An exported simulator retains the updated weights and omits the reading history.

The **If the models are wrong** section also allows ±4 mm error in predicted target distances and a 10% reassignment of prior weight to any distribution over these same models. It compares each two-way decision with retaining the original move under the same losses. Its lower bound concerns *expected* distance reduction under exactly those limits. A single trial can lose. It cannot protect against a missing model, a broken reset, or larger errors. The [derivation and test conditions](fixture.md) specify the finite search and when it abstains.
