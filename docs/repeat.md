# Where did a forecast miss?

Use **Inspect → Compare a repeat** in the [3D laboratory](https://raw.githubusercontent.com/nazeeh111/RealityForge/main/RealityForge.html). The lab replays the same model four times. It changes the starting pose and grip travel separately to show how much each change affects the score. A negative effect is possible when errors compensate.

## A known discrepancy

On the default synthetic harness, leave the controls unchanged and select **Try a 40 mm grip miss**. This adds a smooth extra demand of up to 40 mm in the vertical direction to the first grip. The simulated reference is unchanged. This deliberately mismatched pair tests the diagnostic. It is not a measurement of actuator performance.

- **Saved forecast** scores 15.45 mm.
- **New start only** also scores 15.45 mm. In this example 24 starting point samples are marked as inferred. Their locations coincide with the reference.
- **New travel only** and **Both replaced** score 5.46 mm. The travel effect accounts for 9.99 mm of the original miss. The remaining error includes differences in simulated material and discretization.

Select an alternative while the two motions play or drag the time slider. Teal is the model. Amber is the follow-up. **Largest miss** locates the worst free point in the selected replay. Drag to orbit. Select a point to see its current error. **Save measured replay** saves the recording and model driven by the repeated start and grip path. Open that JSON as a new experiment. Editing it can help design the next experiment. Keep a separate test for any change made after seeing these errors.

## Use a real repeat

1. Choose an editable 3D model, select a material or fitted hybrid and set the intended motion. Confirm the grip set and clock. In **Compare a repeat** use **Save forecast inputs first**. Keep this file and its acquisition time with the independent operator if making a prospective claim. It is a simulator program, not actuator control software.
2. In a separate experiment, record the same object with the same material points, grip membership, units, time origin and coordinate system. Supply the full sequence including the two starting poses. Check the clocks and scale independently. No warping, registration, resampling or alignment is inferred.
3. With that original program open, choose **Load follow-up**. Select [capture JSON](capture.md) or a metric point CSV with the same ID order as the model. For CSV explicitly choose metres or millimetres. CSV adopts the model's branches and grip IDs. A single file without metadata cannot verify those assumptions.
4. Check the maximum differences at reset, in absolute grip positions and in travel. Compare against stationary noise and repeatability from your own rig. Inspect the largest miss for an occluded mark, slipping clamp, wrong correspondence or an unexpected support. A lower error after a replacement is evidence that the **forecast depends on that input**. It cannot distinguish physical slip from a tracking error.
5. **Save private comparison** includes the original model inputs, the complete follow-up and all summary scores. The original session stays open. To recalibrate from repeats, see the [model lifecycle](exports.md). Keep new validation data disjoint.

Only complete recordings with a fixed set of at least two grips are supported. Sensor-assisted playback, equilibrium models and changing grips require their own observation rules. Select the underlying editable model where available. The physical settings, rest shape, learned coefficients and mixture weights stay fixed. For an inferred midpoint between two measured parents, preserve its initial offset from their mean. A model with other hidden connectivity is unsupported. Replacing an estimated starting pose includes the benefit or cost of replacing that estimate. An unphysical mixed command can make this diagnostic unreliable.

## Accounting for two input changes

Let $E_{ij}$ be mean Euclidean error over free points on every frame after the two starting poses. Index $i$ selects the start and $j$ the grip travel, with 0 denoting the proposed input and 1 the follow-up. For each grip use

$$
u_{ij}(t) = x_i(1)+u_j(t)-u_j(1),\qquad t\ge 2.
$$

Leave the first two poses exactly at the selected start. Free positions from frame 2 onward can change scores but cannot affect any simulated path. To average over the order in which information is supplied, report

$$
S=\tfrac12[(E_{00}-E_{10})+(E_{01}-E_{11})],\qquad
T=\tfrac12[(E_{00}-E_{01})+(E_{10}-E_{11})].
$$

Then $E_{00}=S+T+E_{11}$. This is a two-input average of marginal contributions. The interaction $E_{00}-E_{10}-E_{01}+E_{11}$ is the difference between the two orders' estimates of either effect. It need not be small. This identity is descriptive. There is no new measured outcome for either mixed path.

For each run the saved report also gives error in edge vectors, displacement over the nearest sample lag to 100 ms when available, final-quarter error and the peak free-point error. Edges include links incident to grips. The peak of the mean trace and the largest single-point miss may occur at different times.

## Recheck without the editor

Run from a checkout with NumPy and a C++17 compiler. Use fresh names for each output. Both files containing the follow-up are private.

```sh
make
python3 -m forge.repeat work/repeat-model.json work/take.json \
  --out work/checked.private.json --replay work/measured-replay.json
python3 -m forge.repeat work/checked.private.json
```

The last command also accepts a private comparison saved by the editor. It recomputes all four trajectories with native C++ and compares the summaries to within 0.00001 mm, including the point and time indices. Rechecking a file cannot prove when it was made. For a matched recorded example run `python3 -m scripts.real_lab` and then `node tests/repeat.cjs work/synthetic.json work/real-lab/recording.json work/recorded.json`. The real replay reproduces 15.06646 mm for DLO2. Both input effects are essentially zero because the original estimator already had those same positions. No physical intervention is implied. Use the [custody protocol](validation.md) for an independent evaluation.
