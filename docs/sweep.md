# One delayed 3D reading per sample

## Questions and scope

**Primary.** If a cable rig can transmit one extra XYZ position per clock tick, is it better to cycle among several installed markers or always report one? Compare a preselected cyclic rule with a strong fixed-site comparator. **Secondary.** With the very same cyclic readings, does structural revision help against fixed physics and learned alternatives? Separate these decisions. Neither measures open-loop prediction of a motor program.

All six earlier studies are available for development. The motivating result was that one delayed junction reading improved position but worsened short-term response on tracked double forks. Development includes the original calibration motions and already assessed targets, including the first six end-grasp targets per specimen to inspect the reconstruction effect of past readings. **No new specimen is claimed.** The [additional roster](../experiments/sweep/roster.json) holds out complete additional actions on the same eleven named objects. The goal is to probe a limitation and test a remedy on new trajectories. Acquisition, tracking, material batches, actuator forces and robot generalization are outside the comparison.

Do not decode new targets until the roster, protocol, estimator and scorer are locked and pushed in Git. Original repositories were previously downloaded and byte-verified. File IDs, inventory and published metadata may inform the split. Reuse DEFORM and DEFT at the [original revisions](../forge/sources.py). Use eight original calibration clips per object and the same earlier development bank excluding the current specimen. No new calibration or refits on other clips are allowed.

| Original role | New source pool | Included motions by specimen | Total |
|---|---|---|---:|
| Previously scored objects | Unused end-grasp train | DLO2 27, DLO3 30, DLO5 24, BDLO1 40, BDLO3 64, BDLO5 30, BDLO6 22 | 237 |
| Earlier development objects | End-grasp eval | DLO1 5, DLO4 9, BDLO2 26, BDLO4 17 | 57 |

Keep all eligible clips. For each object embargo its calibration and all targets from the original [partition](../benchmarks/split.py). For the four development objects also embargo the first 20 train filenames in lexicographic order to cover exploratory solver checks. Exclude DEFORM file IDs within one ID of any embargoed file. Exclude DEFT intervals within 500 frames under a shared source name. The opaque middle-grasp exception remains recorded in the [source protocol](protocol.md). Positions in different files need not be independent. At preparation, check every contiguous 25-frame window for exact matches to the embargo set per object and stop on any overlap. Report exact matches among additional targets. Keep both pools separate in secondary summaries. A train folder contains motions which may have trained external checkpoints. No external checkpoint or publication score enters this study.

## Instrumentation

Each arm starts from two full poses and a known labeled tree. The realized paths of the two end pairs are imposed through the present tick at 100 Hz, as in the first experiment. Predict samples 2 through 499. No scored position after the start is allowed, including when a particular sensor stream is inactive. No fitting, schedule selection or cross-trial state at test time.

Choose three trunk vertices at zero-based indices floor(n/4), floor(n/2), floor(3n/4), where n is the number of trunk markers. Append the vertex at floor(m/2) of every side chain, where m includes its junction. In the recorded topologies this defines K = 3, 5 or 6 installed sites. Use the listed order, independent of positions. **Exclude all K candidate sites and all four imposed points from every metric**, including single-site and anchor-only methods.

- **Cycle.** Take one XYZ at time 2 from the first site, one at time 3 from the second and so on, repeating in the same order. A reading at time s is first usable at s+1. This makes 497 readings from samples 2–498. No next-frame interpolation is allowed.
- **Static.** For every eligible site separately read only that point on every tick, also with delay one. Evaluate the short and the wide history models below. The instrument count differs. The rate, measurement dimension, precision and output mask are equal. The cycle assumes instantaneous electronic addressing of synchronized point estimates. Total sensing cost is not matched.
- **Burst.** Spend K packets simultaneously at the end of each complete K-tick block, beginning at tick K+1, each with delay one. This costs K floor(497/K) packets, which is 492–495 readings. It is an approximate average-rate control with different peak bandwidth.
- **Longer delay.** Run the cycle with a ten-sample delay and refit the calibration maps to those ages. At time t, the latest additional reading is from t−10. The imposed endpoints still reach t. This is a 100 ms sensor delay, not a 100 ms prediction of unknown commands.

The data are existing dense tracks, subsampled locally. The exercise tests which positions are available to a predictor. It does not retroactively turn off physical markers or prevent an upstream tracker from using all of them. No original instrument was operated in this mode. Coordinate latency, camera noise, shared state estimation and failures of correspondence are unverified.

## Estimators

Reproduce the first [calibration](protocol.md) for both the fixed continuous preload family and the revised family. Keep 48 proposal slots, the same selection objective, four member solves and an equally tuned causal ridge residual with the same length projection. Include the two weighted mechanical means. Additional bases are rigid yaw transport and the original delay learner with length projection. All bases are fixed after the eight calibration clips. Neither the mechanical state nor a corrected free position becomes a future observation.

For each base b fit its own conditional response filter on the eight calibration **in-sample** errors $e_{it}=R_t^\top(x_{it}-b_{it})$. The rotation $R_t$ uses the current horizontal grip chord and gravity axis. At each output phase of period K, list the most recent K packets in reverse order (site order for concurrent readings), each compared with its own prediction at its acquisition time. Denote this flattened vector of innovations by $a_0$. Let $a_h$ use the same packet pattern h whole periods earlier, with zero innovation before sample 2. Use

$$
X = [a_0,\ a_0-a_1,\ a_1-a_3,\ a_3-a_8].
$$

For every calibration suffix tick, reconstruct the history that would be available under each phase in turn. All training responses are permitted on these clips. Never expose all phases at deployment. A static short history uses K=1. A wide static history has the same lag windows and input dimension as a cycle but repeats one address, making its coefficients phase-invariant.

Let H interpolate the latest displacements along the tree, with zero displaced grips and inverse-length edge weights. Each unique sensor supplies a unit Dirichlet basis. For repeated measurements only the freshest has nonzero weight. Copy this map independently for three axes. With packet ages $d_j$, the matrix prior P stacks H, its rows scaled by $0.75 d_j/K$, then two zero blocks. For four blocks with scales 1, 1.5, 2.5 and 3.5 mm use diagonal D repeating these values in metres. Solve

$$
\min_B\quad N^{-1}\|X B-E\|_F^2+\|D(B-P)\|_F^2
$$

with N calibration rows and current target innovations E. Rotate the predicted correction back to the world frame, limit each magnitude to 200 mm, restore grips and starts and apply five in-frame length corrections. The correction can infer a current value at a sensor site for use in projection. It cannot read the true current value. Include output without final projection, a zero prior, the latest readings alone, pure harmonic transport and its first-difference extrapolation. A projected estimate may still violate length constraints. This is a conditional estimate of motion, with no claim that a learned correction is a physical force.

## Decisions made in advance

Use `revision_cycle` as the sole prespecified candidate. Compute mean Euclidean position error in mm over unknown points and the 498-step suffix, then average motions per object and weight the 11 objects equally. Use paired differences with positive values favoring the candidate. Resample 11 entire object vectors with replacement 10,000 times using NumPy's default generator and seed 54177. Report the 2.5 and 97.5 percentiles. Object names may share apparatus or material, so this interval is descriptive.

1. **Schedule.** Compare against the best static score per object, jointly minimizing over sites, both history widths and all four base predictors, with ties resolved by method name. This is an intentionally advantaged comparator chosen in hindsight. It cannot be deployed on an unknown motion. Also provide implementable static choices by minimum mean calibration error per base and a more extreme comparator minimizing separately on each target clip. Static estimates themselves get only one fixed stream.
2. **Representation.** Compare against the best overall mean of preload, delay and transport with the same cyclical readout. Reselect the rival on each bootstrap draw. All results remain conditional on the fixed site inventory.
3. For the primary decision require 1 mm and 10% lower position error, wins on at least eight objects, a positive lower bootstrap endpoint, no increase beyond 0.25 mm on the mean 100 ms displacement error, and no failures. For representation use the same criteria but require 2 mm absolute gain. Further comparisons against bursts, the extreme hindsight comparator and the anchor-only revised model are descriptive using the primary thresholds. They do not establish additional primary decisions. Report relevant endpoints even on failure.

Measure vector error on spans with both ends in the scoring set, largest error and last 100-sample mean. Place an optical station 100 mm yaw-left of and 40 mm below the initial marker at the tip of the last arm. On a straight cable choose the uninstrumented trunk point nearest the index midpoint, breaking ties toward lower IDs. Starting at frame 50, stop on the first predicted distance within 70 mm or at the last frame. Report actual distance in excess of the best recorded choice. Even an exact position model can trigger before closest approach. Report marker error as well as regret. No planning gain is required for the motion claim. Do not use hindsight scheduling on an estimate that consumes future measurements.

Every method must be present. Charge a fully unavailable clip 1,000 mm for every reported metric. A nonfinite or unstable estimate invalidates all methods for the clip and blocks any pass. Missing measurements, unexpected errors, source or digest mismatches and malformed prefixes stop the study. Count preparation, training, rollout and observation costs separately. Report object and clip scores. No output-only correction can change motions or thresholds.

## Procedure

The custodian process prepares disjoint calibration, boundary, individually addressed packet streams and outcome files. For each clip the predictor commits open estimates before reading sensor files. Each individual filter consumes its own stream and the same precomputed base, with no inter-filter update. The scorer opens labels only after a full manifest is sealed. It rechecks each input, scheduled reading and outcome against the original records. Predictions are retained locally at binary32 precision on scored landmarks. The first motion of each object must agree with shortened boundary and observation streams at five prefix lengths, in binary64 before serialization, within $10^{-9}$ m. These are software boundaries in one operator's workspace. An independent study needs isolated data custody.

Follow the [source terms](audit.md) and run from a clean checkout. Use fresh output paths. The [check](../scripts/sweep_check.py) exercises only a previously assessed target and tests rejection of a changed forecast. The additional roster is never used in that check.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
make
python3 -m unittest discover -s tests -p test_sweep.py -v
python3 -m scripts.sweep_check --name DLO2 --out work/sweep-check
python3 -m experiments.sweep.run prepare
python3 -m experiments.sweep.run predict --jobs 3
python3 -m experiments.sweep.run score
```

## Pre-freeze clarification after independent review

The response condition compares the same two predictors chosen **by position**. Additionally report for every branched specimen the 100 ms displacement error of `revision_cycle` against `revision_open`, the calibration-selected static readout, the joint position oracle and the revised static readout that minimizes response error on that specimen. The BDLOs are six motion-capture analogues of the earlier double forks. They do not replicate the earlier junction address, tracker or sample rate. A position result alone cannot resolve the earlier response issue.

The cycle has K separate coefficient matrices where the wide static readout repeats a single matrix. A tied cycle control reorders columns by permanent site identity, uses the schedule's actual phase at each calibration time, averages the phase priors and fits one matrix at the same dimension and row count as the wide static readout. Its stored phase arrays are permutations of one set of coefficients. A schedule result concerns the sampling and estimation system together. The paired contrast between `revision_tied` and the same-family wide static readouts addresses differences in learned coefficient count.

For each specimen use the **first successfully predicted** clip for the prefix checks, record its key, and count unavailable clips separately from failed scores. Reconstruct the permitted driver independently and verify all eight calibration arrays in order against the source at scoring. A discrepancy stops the study.
