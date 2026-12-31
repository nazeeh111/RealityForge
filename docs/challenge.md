# Test a missing support

A group of forecasts can agree for the wrong reason. In this exercise one reset rules out all six original models. Supply a possible cause, keep several alternative explanations and choose a different move to check them.

## See it in the 3D lab

1. Open [RealityForge.html](../RealityForge.html) locally. Choose **Open → Investigate a hidden support**. In **Model → Environment** click **Try a hidden shelf**. Keep the default point P6.
2. The example uses **Move right** with a simulated plane at 231 mm, placed below the initial cable and grip path. It generates one reading from the first active model plus this plane. The measured quantity in this exercise is the simulated change from frame 1 to frame 160. It is about +77.87 mm in Y and −2.77 mm in Z.
3. At a tolerance of 10 mm per coordinate, the nearest original prediction misses by **72.78 mm**. Three modified models, M1, M2 and M4, fit. The number is the original model index. Passing models may be physically redundant.
4. The lab chooses **Sweep**, frame **112**, as an independent reset test. The narrowest gap across the two prediction sets is **29.76 mm** along the more informative axis. Scrub the two predicted shapes, orbit the view and return to the test frame.
5. Choose **Simulate this repeat**. It uses the same hidden model on a different reset. All three alternatives still fit both readings. Use **Save world after both checks** and open that file to edit the retained models. The displayed trial remains the first motion. **Save both checks** retains the requests and answers for independent replay.

The shelf readings are generated with the editor's solver. Both compared curves in the repeat view are predictions. The exercise does not establish that a shelf exists in a recording. With the branching synthetic example at P5, the best repeat permits overlap. The lab reports this even when all tested changes can be predicted closely.

## Use separate measurements

Open your calibrated world. In **Plan** select a free marker and **Compare moves → Test a missing support**. Pick the reset movement corresponding to the available measurement. The default maximizes the smallest predicted drop among active models. **Preview the original move** shows the grip path, clears the plan and returns to editing. Recompute to enter the result.

Use a time-aligned trace in the model's frame with Z up. Take the Y and Z coordinates at the displayed frame, subtract those at frame 1 of that movement and convert both differences to signed millimetres. A stable additive offset cancels. Check scale, axes, timing, drift, resets, grip placement and support survey independently. Include uncertainty from *both* readings and model error in the tolerance. The default 10 mm is an assumption. The lab cannot verify the provenance of entered coordinates.

Leave the plane field blank to check the active models alone. Otherwise enter a separately surveyed horizontal surface height in mm. An existing higher floor remains in place and identical floor edits do not get a second vote. A height that intersects an initial point or imposed path including radius is rejected. This screen omits between-sample motion, other apparatus geometry, bending limits, torque, forces and hardware safety. It does not control hardware.

For each answer keep every model within tolerance on **both** axes. Reuse the old fit weights across the two menus, then normalize the surviving weights. This convention is a user assumption. Zero-weight models stay inactive. Zero survivors withhold the world. More than twelve retain the check only. An entered measurement never becomes a synthetic motion capture.

## Why that repeat?

For each other eligible reset at 36%, 70% and 100% of the movement duration, compare the original active set to the surviving new plane models. For the two-component predicted changes $a$ and $b$ in mm, compute

$$
D(q)=\min_{a,b}\max(|a_Y-b_Y|,|a_Z-b_Z|).
$$

Choose the largest $D$, breaking ties within $10^{-7}$ mm by movement then time. Display the pair that makes this test hardest. Two closed error boxes of component radius $e$ can intersect exactly when their centers are at most $2e$ apart in maximum norm. The lab adds a $10^{-8}$ mm tolerance when testing membership. If $D>2(e+10^{-8})$, every original and every surviving plane prediction have disjoint boxes. A new reading can still miss both sets. A repeat does not revive a model that failed the first check. Separation is conditional on this finite list and its error assumptions.

Before checking the second answer, save the first **support check**. It contains the next question and both prediction sets. Reset independently and enter both changes for that second move. If no common explanation remains, check for a different fixture, slip, an incorrectly tracked marker or inconsistent timing. A failed comparison alone cannot identify the cause.

## Replay privately

These files can contain poses, fitted models, manual measurements and grip paths. Keep them local. With NumPy and C++17 in a checkout, put the downloaded files under `work/` and choose an unused output path.

```sh
make
python3 -m forge.challenge work/support-check.json
python3 -m forge.challenge work/both-checks.json --out work/updated.world.json
```

The native solver replays the original menu, screens the proposed plane, repeats the new solves, checks the question, and intersects the answers. Replaying a file cannot verify when it was created or how its measurements were obtained. For prospective use, keep the question and response with separate custodians as in the [validation protocol](validation.md).

The [retrospective missing-sphere analysis](../results/exploratory/support) motivated this interaction. The [independent simulation protocol](expansion.md) uses a different simulator, paired end drives, different support shapes and a different observation rule. Neither study measures the performance of this shelf interface on hardware.
