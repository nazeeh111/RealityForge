# Does a single delayed observation improve a branched cable forecast?

## Freeze and scope

This is an additional test after the four earlier decisions and the manuscript draft. It is motivated by poor transfer to a changed grip and by a failed simulated measurement policy. Use the existing CPU kernel and test a different question in the same family of deformable objects. Can a model blend competing mechanical responses locally, and can observed discrepancies on calibration motions tell us **where** to make one more measurement?

The [roster](../experiments/branches/roster.json) and [code lock](../experiments/branches/lock.json) must be published before decoding any new trajectories. Allowed development evidence includes the four completed studies, their development motions, synthetic trees, and the new [tracker source, data documentation and Git inventory](https://github.com/roahmlab/trackDeform3D-core-tracking/tree/d8cff606f0dda3d6453025d8bf20259039e5db15). No per-window summaries or coordinates from either new folder may be used to design the predictor, split or tests.

These are tracked estimates in two folders from the same group as earlier studies. They can share hardware, operators and physical specimens with previous releases. The two groups allow a descriptive stress test. They do not support population intervals. Each new folder represents an unfamiliar observation and branch configuration before adaptation. This test does not verify novel physical materials or independent cameras.

## Assignment and information

Read all raw `3d_keypoints.npz` paths from `branched_rope` and `branched_wire`. For each group, sort `4sec` files by SHA-256 of the UTF-8 string `fork1/` followed by the repository-relative path. Choose the first file from each of the first eight distinct chunk IDs. Use those eight full recordings as calibration in key order. Embargo all other windows of those chunks. Never use the embargoed windows as targets, validation data or extra training. No outcomes are pooled across groups. Use directory names only as condition labels, without inferring duration or speed from them.

| Folder | Calibration | Embargo | Remaining 4sec | Primary 2sec | bdlo_contact |
|---|---:|---:|---:|---:|---:|
| Branched rope | 8 | 19 | 99 | 50 | 13 |
| Branched wire | 8 | 13 | 47 | 40 | 0 |

All 249 eligible trajectories run from the two starting poses to the actual last sample. Perform a sliding exact 15-sample overlap check after converting to SI and lexicographically ordering points within each frame. This is invariant to arbitrary renumbering. An overlap with calibration invalidates the split and stops the run. Report test-test overlaps without exclusions. Approximate repeats and physical overlap across differently named chunks can escape this check.

The raw `full` coordinates use 30 Hz, camera millimetres, and the conversion `(x,z,-y)/1000`. Use the released `edge_connection` without reference lengths or smoothing. A branched initializer [lists the two end-effector segments first](https://github.com/roahmlab/trackDeform3D-core-tracking/blob/d8cff606f0dda3d6453025d8bf20259039e5db15/initialization/wire_initializer.py#L900-L929) and [concatenates their edges in segment order](https://github.com/roahmlab/trackDeform3D-core-tracking/blob/d8cff606f0dda3d6453025d8bf20259039e5db15/initialization/wire_initializer.py#L771-L792). The tracking driver saves its edge list. We designate the first two leaves encountered in the edge list as **anchor proxies**. Require each arm to end at a different junction and exactly two junctions. There is no independent record of the gripper mapping available to this forecast. These are two boundary traces measured in a tracked graph. Treating them as literal robot commands or the contact directory as verified collisions would overstate the evidence.

The **open loop** receives topology, interval, horizon, both full initial poses and the two anchor positions up through time t. No later observation may change an earlier estimate. The **extra observation** is a stream at one point for the whole trajectory. At time t a measurement through t−1 may be used. Frame 2 therefore still uses only the two poses. No controlled point is inferred using a later frame. The structural comparison runs first. Its full prediction manifest must be sealed before opening any additional measurement traces. The extra channel is optional, explicitly observes more data, and does not count as an open-loop forecast. Each site trial reads a separate one-point file, with no state shared between choices. All estimates must be sealed before the scorer reads outcomes. A single operator with access to all local files remains a limitation.

## Spatial response model

Resample each of the three trunk sections and two or three free arms into four edges by arclength at frame 1. Order the lower-degree fork first, breaking a tie by the supplied anchor order. Within a fork order free arms by apparent length at frame 1, longest first. This produces 21 or 25 model points. Orientation about the cable axis and material correspondence between clips remain uncertain. The two anchor coordinates, both forks and free tips have exact correspondences on both grids. Only displacements from a yaw-transported starting shape with linearly distributed chord change are interpolated back. Apply five length corrections using the original graph and its frame-1 lengths. Never score generated points.

Four menus use twelve slots each, six substeps and sixteen solver sweeps per sample. Two fixed menus impose either the two points alone or a translated adjacent tangent at both. A third fixed-law control uses all the same point and tangent assignments as revision without changing the rest of the fixed laws. It reuses the identical slots from the first two banks. They cross three bend rates with four parameter proposals for rest memory, damping, relative branch and brace stiffness. The revision menu also allows a released junction, tension-only links, a refined mesh, alternate lengths, a retained socket angle and one self-contact hypothesis. For every member compute the driven and stationary trajectories with the earlier [drift gate](markerless.md). Total cost is 72 solves per clip, shared across readouts. Compare one best member, a weighted physical mean, a single learned mixture, independent local mixtures and graph-coupled mixtures for each menu. Cap unprojected response displacements from transport at 180 mm.

Let `P_i` contain the three-vector member displacements at node i as columns, `y_i` the measured displacement from the same transport, `w_i` the signed coefficients, and `e_i = P_i w_i − y_i`. Minimize

```text
mean_clips mean_time [
    sum_i ||e_i||² + 0.85 sum_edges(i,j) ||e_i − e_j||²
] + (0.014 m)² sum_i ||w_i − p||²
  + (0.018 m)² sum_edges(i,j) ||w_i − w_j||²
```

The common prior `p` is proportional to the exponential of negative excess calibration error divided by the larger of 2 mm and 15% of the best error. Independent node regression removes both edge terms. The global version uses one common vector and no edge terms. The coefficients need not be positive and have no interpretation as material properties. Fit an additional causal ridge correction on the mean and coupled predictions separately. It uses drive-history lags of 1–75 frames, decaying initial conditions and the simulated state, in a horizontal frame. Regularize by 0.45 after standardization and clipping. Also fit a delay-only head and compare transport without a correction. The [implementation](../experiments/branches/fit.py) fixes all constants.

## Sensor selection and fusion

Sites are both junctions and all free tips. Score the identical set of all original degree-two points even when no sensor is used. No eligible site can earn a direct score. Compare edge vectors only on edges connecting two such points. A 3D sensor consumes one observed point per sample. Each model sees the **same** selected site. Uniform placement averages losses of each separate possible site. A topology-only control selects the fork with least total unweighted graph distance to the scored landmarks, breaking ties by chart order. A disagreement rule selects the site with highest calibration variance across the twelve revised physical responses. Keep all per-site estimates for the proposed predictor.

Fit a map from the prior sample's prediction residual at the sensor, its difference over two samples, and a further five-sample difference, to the current unobserved residuals. Work in the yaw frame. Shrink the first three coordinates toward a graph harmonic extension with zero response at the anchors. Shrink the higher differences toward zero. The ridge scales are 6, 12 and 18 mm, squared. Cap the adjustment at 180 mm before transferring back to the observed grid. No correction becomes an imposed mechanical boundary. Compare a pure harmonic extension and a four-sample delay using the same gain.

Generate calibration residuals out of fold. Split the eight calibration motions into four consecutive pairs. To select the site, withhold one pair, fit the base models on the other six, and obtain six residual histories by inner refits that each exclude another pair. Fit the gain to these histories. Predict the outer pair for each site. Minimize the resulting mean error over the eight clips and the four coupled hybrid models, with ties in chart order. Refit base models on all eight. For deployment fit all gains on the eight outer residual histories. Calibration covers eleven distinct subsets, with simulations reused. No parameter adaptation is performed on a scored trajectory.

Two further checks address shared tracking errors. In the placebo, substitute the first calibration motion’s out-of-fold residual at the chosen site, rotated into the current yaw. Hold its last sample if the new record is longer. No new reading enters this control. For the distant-point metric exclude even the immediate neighbors of **every** candidate sensor. These tests can expose purely local reconstruction gains. The signal and targets still share a tracker and may share drift. An independent instrument is necessary for a physical measurement claim.

If segment order changes, the two designated leaves can change. Similar-length arms at the same junction can also swap identities. The tests include order reversals, reindexing, ambiguous ties and this deliberate failure of agreement under segment permutation. The attachments remain assumptions. Record raw IDs, segment order and measured openings for any replication. Do not use suffix information to repair a suspect mapping.

## Decisions and costs

The primary condition uses all 90 `2sec` sequences. Report the other 146 regular and 13 contact-folder windows separately. Average Euclidean position errors in mm over the complete suffix and scored points, then clips within group, then the two groups equally. Define the following separate decisions.

1. **Structural revision.** Compare `revision_coupled_hybrid` without an additional observation with the lowest mean of all fixed-menu readouts, delay and transport. Also require a positive gain against the best fixed comparator selected separately in each group. This is the only decision about superior open-loop representation.
2. **Value of a measurement.** Compare that same model using the selected site through the last available sample t−1 with its own open-loop estimate. This is an information gain test. Also report the strongest same-sensor alternative using either fixed graph, delay or transport. A measurement gain alone cannot establish a structural advantage.
3. **Placement.** Compare the selected location with a uniformly random site on the same predictor. Require a gain of at least 1 mm, positive gain in both groups, a strict majority of positive paired chunk averages, and error no greater than either the spread-based or topology-only choice. A positive measurement result does not imply a positive placement result.

The first two decisions each require at least 2 mm and 10% reduction, a positive reduction in both groups, a strict majority of winning acquisition chunks counted equally, and no more than 2 mm increase in mean online trigger regret. Place the camera target 100 mm to yaw-left (lower-degree junction first) and 40 mm below the eligible trunk point nearest half arclength, as in the [first study](protocol.md). Choose the first sample from frame 15 predicted within 70 mm, otherwise the last. Retrospective full-path timing with the sensor would know future measurements. Report it only as a diagnostic. Also report first and last 30-frame, worst, edge and 100 ms displacement errors. Frame coverage for short clips can overlap.

Any reconstruction or numerical failure invalidates all passes. Preserve available predictions. For completely unavailable forecasts assign 1,000 mm on all reported metrics and mark the failure. Any missing combination, unverified source, changing seal, calibration failure or unexpected code error stops the test. Do not change fitted methods after opening the data. Archive any repair. Count CPU and summed task wall time for preparation, calibration features, fitting, open-loop mechanics and readout, sensor assimilation and additional site controls. Use one numerical thread per process.

## Reproduce

The [external release terms](audit.md) apply. Run in a new directory with the project prerequisites. The preparation adds both raw tree folders to the local sparse checkout. Preparation verifies the roster, related source revisions and executable lock. A separate check, `python3 -m scripts.branch_check --work work/example-check`, uses synthetic data, checks prefix invariance and verifies rejection of a deliberately damaged prediction. Use a fresh output folder for it.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
make
python3 -m experiments.branches.run prepare
python3 -m experiments.branches.run train
python3 -m experiments.branches.run open --jobs 3
python3 -m experiments.branches.run sensor --jobs 3
python3 -m experiments.branches.run score
```
