# Can a rail on the other side be predicted from a one-sided history?

The [short-travel study](../results/clearance) missed a rail absent from its training archive. Reuse those 24 earlier **rail only** simulations as history for a new experiment. Each history was run with the rail at Y = −44 mm. No archived calibration response comes from the opposite side. Can an estimated model and the reflection of an old prediction error tell us where the cable will go after the mount changes? This is a controlled test of transfer within a simulator. It assumes a known fixture design and symmetry. It does not reconstruct an arbitrary obstacle or transfer from a photograph.

## Freeze and information rules

- The development check may use the old demonstration seed 371, one cable under all three conditions and artificial test cases. The preceding study and its errors informed this design. No earlier test sequence counts as a new specimen.
- Before producing the new inputs, freeze these instructions and the [source](../experiments/sides). Draw 24 independent parameter vectors with seed 5063721 from the same generator. Cross each with rail at Y = −44 mm, rail at Y = +44 mm and a separate stress case with the rail absent. Retain every specimen. The two rail positions have equal weight. The empty case is excluded from the primary mean and hidden from the predictors. That type of scene is familiar from prior work, but no empty training response enters the archive.
- Forecast from two starting poses, 13 named points, nine proposed grip paths, a one-sided library of 24 earlier motions per program, nominal apparatus dimensions and the known analytic family of starting curves. Contact history from the library is available. At test time the actual fixture, forces and material coefficients are withheld. The two alternatives have the same start for a given specimen. After planning, the only additional observation in a sensing arm is a single simulated binary answer. No label or observation from one test condition enters another.
- Build both nominal templates and seal every forecast, question, threshold, choice of weights and answer branch **before** running any of the 648 new reference trajectories. Check source locks and input hashes. Recompute forecasts during scoring and compare hashes exactly. Confirm all nine command arrays and initial poses against the reference generator and check case parameters. The predictor, reference and scorer use separate functions on one machine. This is procedural separation. An independent operator should retain all outcomes and hide the reference seed.
- Each reset lasts 1.6 s. Score the six intervention trajectories in full, samples 2–160. The three diagnostic actions start at the same reset. One is an inward press, and two sweep laterally in opposite directions. Use the six [new displacement pairs](../experiments/sides/rig.py) for interventions. Timing remains a half cosine. The earlier archive includes some diagnostic movements. There is no claim of generalization to arbitrary time profiles.

## What changes and what stays known

Both the reference and the nominal predictor use the same articulated chain in MuJoCo 3.1.6 with the [driven base](touch.md#two-ways-to-drive-the-same-geometry) and 20 integration steps per 10 ms. This is an unusually strong advantage. The measured starts determine length, sag and lateral amplitude exactly in this generator. Recover half-width from the last X, starting height from the first Z, sag from the middle Z and lateral twist amplitude from point 3. Set nominal density to 0.1025 kg/m, bend stiffness to $10^{-2.225}$ in the simulator's joint convention, zero stiffness gradient, damping 0.000135, friction 0.435 and cable radius 4.5 mm. The nominal rail is parallel to X, with half-length 120 mm, radius 37 mm and axis height 129 mm. The test generator varies the physical coefficients and mounting height. None of them are fitted to a new response.

The mount alternatives differ by the orthogonal reflection $Q=\operatorname{diag}(1,-1,1)$. In this model gravity and scalar joint and friction laws are invariant under that reflection. To simulate the other side, reflect the start and both proposed grip displacements, run the original instrument, then reflect the positions back. Forces are reported as unsigned total normal reactions. A test compares this construction against placing the rail directly at +44 mm in the scene. Symmetry is an explicit prior. No learning algorithm discovered it. In particular, the two poses can be represented by a **single fixed graph** with two values of a placement parameter.

The [end-link clearance and quality checks](clearance.md#instrument-and-controls) apply to every archived motion, nominal solve and applicable reference condition. Require positive screened margin, maximum distal error at most 5 mm, maximum root discrepancy at most 0.01 m/s², peak simulated normal reaction at most 5 N and sampled penetration at most 1 mm. The motion bounds are the same for the reflected scene. Preserve finite failures and stop without a pass on missing commitments, integration warnings or invalid traces. None of these tests approves a hardware action.

## A transferable discrepancy

Let $s$ select the original or the reflected candidate, $Q_s$ denote identity or reflection, and $F_s$ be its nominal forecast. For a proposed move find the closest old pair of three-dimensional grip displacements after transforming both into the historical frame. Use squared distances in mm, rounded to eight decimals, with array order on ties. Write $Y_i$ and $F_i$ for the old simulated and nominal trajectories at this address. The candidate is

$$
X_{is}=F_s+Q_s(Y_i-F_i).
$$

Use the same time index, reset the starting poses and restore driven points. For each side, weight histories by $\exp[-\operatorname{mean}_j\lVert x_{ij}-Q_s x_j\rVert^2/(2(10\,\mathrm{mm})^2)]$ on the complete starting shapes. Normalize within side and split mass equally between the sides. A contact event means that the total positive support-normal force exceeded 5 mN on at least one integration step of the interval. The corrected event probability averages the nominal indicator and its paired archived indicator. It is a forecast of a label. It need not match intersection by the corrected polyline.

All methods have the same input allowance. A shared cache avoids repeating identical nominal simulations. The labels below refer to [implementations](../experiments/sides/method.py).

| Arm | Difference from the two-sided corrected estimate |
|---|---|
| `reflected` | The stated rule with both placements |
| `uniform` | Assign equal mass to every earlier specimen |
| `mechanical` | Predict from just the two nominal simulations and their event flags |
| `transport` | Replace both nominal solves by linear interpolation of grip displacements on the new or old starting shape. Carry only the archived event labels |
| `half` | Average the corrected and transport positions before averaging across worlds |
| `shared` | Add the mean difference from transport across sides to each empirical response, retaining the separate event estimates |
| `collapsed` | Marginalize the side within each historical index before querying. Retain one trajectory per earlier object |
| `minus`, `plus` | Keep one placement fixed, with full correction and weighting |
| `shape_only` | Keep two nominal placements but reuse the original-side discrepancies and weights on both, ignoring the transformed action and error |

The `shape_only` comparison changes several choices at once. Its separate vector control `unturned` keeps the same priors, addresses and flags as the proposed predictor, changing just the sign of the lateral residual at the positive mount.

The archive is learned nonparametrically. No neural pretraining or tuning on the new objects is allowed. Each arm may use at most 24 old and two new nominal batches per specimen, shared across all observation rules. The empirical alternative can be cheaper. A benefit over one fixed pose would establish predictive value of retaining placement uncertainty under these assumptions. It would not distinguish a change of graph from a parameter choice.

## One reading, then six different actions

Issue four forecasts per method. The first uses no diagnostic. The second always reads vertical displacement of point 6 at 1.45 s on the negative lateral test, thresholded at its prior mean. The third chooses the question and threshold that maximize the expected decrease in squared trajectory error, using [the finite search](touch.md#information-and-policies). The fourth, **matched** condition supplies every method with the identical diagnostic, sample, axis and numerical threshold selected by the reflected method. It updates each model with its own likelihood for that question. This separates estimator performance from selecting a different observation. The 18 possible questions use point 6, Y or Z displacement since sample 1, sample 65, 105 or 145, and one of the three diagnostic movements. The reading has independent uniform noise of half-width 6 mm. Use the prior on a branch with probability below $10^{-12}$. Issue the mean free trajectory and event probabilities for each answer. Compute errors first and integrate them over the **true simulated** answer probabilities. Use one diagnostic across all six intervention predictions on a given cable and support, without updating between actions.

The downstream calculation moves the center of an ideal 8 mm radius spherical observation volume along the predicted locations of points 4, 6 and 8, each separately, on frames 81–160 of each intervention. Charge a miss when the actual simulated point is farther than 8 mm away. This tests forecasts conditional on prescribed action, without a visibility, speed, actuator or image formation model. No additional reading feeds back.

## Success criteria

The **primary comparison** asks whether the reflected correction with one selected bit improves mean Euclidean 3D error against the strongest global no-bit estimator, including those with both placement hypotheses. Average all ten free points, all 159 samples, six interventions and both rail conditions within each of 24 independent simulated specimens. Require 1 mm and 10% lower error, 16 strict specimen wins by more than $10^{-9}$ mm, a positive lower 95% bootstrap endpoint and all numerical checks. Additionally require no more than 0.25 mm degradation in mean interior edge-vector error or 100 ms displacement error, and no more than .02 worsening of the interval contact Brier score. For contact classification use probability at least .5. Include average final 40-sample and per-action peak errors.

Resample 24 whole specimens together with all nested conditions and actions. Draw 20,000 multinomial replicates with seed 149273. Reselect the global rival within each draw and count how often it wins. Intervals are descriptive conditional on this instrument and history. No adjusted multiplicity claims.

Apply the same gates descriptively against all four observation rules of the single-placement and collapsed alternatives, against every other active or fixed one-bit policy, against all alternatives on the identical matched question, separately against the unturned vector control on that matched question, and against active mechanical, unreflected-error, shared and uniform controls. Compare directly with the fixed question of the proposed method. For the virtual observation task require an absolute reduction of five percentage points and the same other checks. Report the paired average, each placement separately, and the absent support stress condition. No additional fitting or alternative validation split may replace a failed comparison.

## Reproduction

Use C++17, NumPy and the [MuJoCo 3.1.6 setup](fixture.md#reproduce). Run from a new checkout. The first archive command regenerates just the historical rail subset. Skip it if reusing the completed, original short-travel study with its released simulation receipt. To avoid mixing another local realization with those receipts, use a clean checkout for an independent run.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
make -f native/driven.mk driven
python3 -m experiments.sides.rig archive --jobs 2
python3 -m experiments.sides.rig history --jobs 2
python3 -m experiments.sides.run freeze
python3 -m experiments.sides.run prepare
python3 -m experiments.sides.run templates --jobs 2
python3 -m experiments.sides.run forecast
python3 -m experiments.sides.run verify
python3 -m experiments.sides.run simulate --jobs 2
python3 -m experiments.sides.run score
```

For the one-object rehearsal, use `python3 -m experiments.sides.rig practice` and add `--dev` to prepare, templates, forecast, verify and score. Skip simulate. Use a new `--root` under `work/` to repeat a run. All dense arrays remain local.
