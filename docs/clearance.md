# One reset measurement with uncertain contact and grip limits

**Scope.** This is a prospective simulation test of a decision rule in the [instrument panel](instrument.md). It also repeats the [paired motion comparison](touch.md) with much shorter downward travel. Model errors are allowed. Assembly, sensor and contact performance on hardware are unknown.

## Why change the question?

The preceding benchmark observed large force peaks during a diagnostic press. Two simulated grips missed the acceleration tolerance. The goal-specific bit improved on no reading by less than 1 mm, lost to a single common question and did worse on an unmodeled support. Now protect against plausible supports without assuming a reliable prior over them. Charge for an experiment. Compare to a free choice of *any random mixture* of actions. This prevents an uninformative instrument from earning credit just because its noise randomized the action.

The new test changes the movements, candidate readings, training data and primary loss. It cannot establish improvement over the old benchmark by comparing the two scores.

## Freeze, training and custody

1. Use the earlier development seed 371 and one cable only for the full rehearsal. Simulate the first ten of the older 12 library specimens, seed 409977, with three diagnostic and six earlier movements under each nominal support type. These 270 simulations are the entire archive. No responses from the preceding 24-specimen study are used to fit or select a model at test time. That study informed this design.
2. Lock this document, [method](../experiments/clearance/method.py), [driver](../experiments/clearance/rig.py), [orchestration](../experiments/clearance/run.py), [scoring](../experiments/clearance/score.py), [decision solver](../native/banks.cpp) and the preceding method locks in Git before generating new inputs. Use 24 new independent parameter draws with seed 706318. Use all 24, including boundary failures. The common generator and matching numerical instrument favor transfer.
3. Cross each draw with free space, plane and sphere. Keep a rail outside that menu as a separate stress test. It is familiar from earlier studies, absent from this history. In both settings the predictor gets only two complete starting poses, the proposed grip programs, the nominal support menu and the fixed archive. No target support labels, parameters, forces, future free positions, later image frames or duration inferred from outcomes are allowed. The horizon and proposed programs are known by design.
4. Before producing any new reference motion, commit both branches of every decision, distributions, probe thresholds, forecasts of the free positions and contact probabilities. Hashes are stored for the dense outputs. Check the complete issued manifest before simulation. Recompute the plans and forecasts on scoring and require agreement with all commitments. Resumable steps may reuse only matching inputs and complete receipts. This is procedural separation on one machine. For independent validation a second operator should hold the generator, material parameters and outcome files, and retain a timestamped copy of the submitted forecasts.

## Instrument and controls

Use MuJoCo 3.1.6 and the [driven base](../examples/mujoco/driven.cpp) from the preceding test with 20 integration steps per 10 ms sample. Each run contains 13 points, of which 0 and 1 translate together and 12 has a compliant attachment. Hold at reset for the first two samples. Use the same smooth half-cosine command envelope with new displacement pairs in mm. The six options at test time differ from their corresponding archive commands. The three diagnostic programs match between library and test. Each takes a fresh reset. The 864 test motions cover nine programs, four surfaces and 24 specimens.

Check that, before simulation, the entire prescribed path of P1 and P12 stays farther from any support solid than the length of the immediately adjacent mobile link plus 6 mm radius and 5 mm of tracking allowance. Bound the plane height by 162 mm. Bound the rail axis by 120 mm in absolute X and 138 mm in height. Its radius is 37 mm. Bound the sphere center by 9 mm in absolute X and its radius by 55 mm. The two monotone end trajectories lie within the coordinate envelopes of their starting and ending points. The screen protects the links immediately next to the grips conditional on the tracking allowance. It gives no clearance guarantee for interior links or real grippers.

The following quality checks apply to **every** calibration configuration and all members of the relevant test group. The rail group is assessed separately. Require positive screened clearance, distal discrepancy at most 5 mm at every sampled position, both earlier acceleration residuals at most 0.01 m/s² over all substeps, simulated peak support-normal force at most 5 N and sampled capsule penetration at most 1 mm. Compute penetration on segments by minimizing distance to the plane, sphere center or finite rail axis and subtracting radii. The two rail endpoints and the infinite axis supply the candidates. The thresholds are numerical screens selected after calibration and development. No safe physical load follows. Stop without a pass on missing trajectories, numerical integration warnings, nonfinite results or a failed commitment. Retain all finite mismatches.

## Forecasts and information

Retain the [paired transfer rule](touch.md#candidate-worlds). The nine models use the same library budget and eligible observations.

- **Corrected** predicts a mean of six mechanical laws under each proposed support and adds the archived error from the paired older action. The 30 worlds retain individual discrepancies and archived event indicators.
- **Empirical** replaces mechanics by transport interpolated linearly between the grip translations, then transfers the archived residual. **Half** averages these two forecasts. **Shared** applies the same mechanical displacement correction across support types while retaining each archived discrepancy from empirical transport.
- **Local** uses corrected trajectories with a kernel over the previous cables. Give earlier start $x_i$ weight proportional to $\exp[-\operatorname{mean}_j\lVert x_{ij}-x_j\rVert^2/(2\,(10\,\mathrm{mm})^2)]$ within each support, where $j$ indexes the 13 points. Other learned models weight all ten archival specimens equally.
- **Mechanics** uses all 18 uncorrected physical hypotheses and nominal geometric contact flags. **None**, **plane** and **ball** keep that support alone with its ten corrected histories. The single-support models have fewer worlds. No model receives a true support label for the new cable.

The only optional measurement is the vertical displacement of P6 from sample 1 of a specified diagnostic at step 65, 105 or 145. This gives nine choices before threshold selection. Read one bit after adding uniform noise on ±6 mm and, in the primary comparison, a common unknown instrument zero in ±2 mm. Use strictly above the cut for yes. Average over the uniform noise analytically. No scalar contact channel is available. Each target gets an independent reset. One reading cannot be reused across the 18 requests to infer a subject identity.

## Decision task

For each of P4, P6 and P8, keep its initial X, shift its initial Y by −65 or +65 mm and request absolute Z of 90, 155 or 235 mm. The loss is mean 3D distance over the last 20 samples plus 30 mm times the fraction of these intervals containing a total positive support-normal force over 5 mN at any integration step. Add **0.25 mm** when requesting a reading. These are preference weights. Regret subtracts the best realized loss of the six moves, without the measurement fee.

For each proposed action pair and threshold, the [finite minimax solver](instrument.md#why-the-free-lottery-matters) takes the largest expected regret over the support-specific priors and allowed zero errors. It also solves the no-reading game over all randomized mixtures. Retain the best fixed action unless a reading with its fee beats a verified lower bound on the free mixture value. This deterministic rule is **protect**. The separate **option** control falls back to the free mixture on a skip. **Unrestricted** omits the free-mixture check, still charging the fee and comparing against a fixed move.

The three no-reading policies are the minimax fixed action, the optimal minimax mixed strategy and the best move under the average prior. Further controls assume equal support weights and zero offset. They optimize the threshold for this goal (**uniform**), expected cost over all 18 goals (**common**) or reduction in expected squared trajectory uncertainty (**motion**). The common control picks a question under mandatory use before charging for it. A second shared question (**priced**) minimizes the mean of the smaller of the no-reading cost and the one-bit cost plus fee for each goal. For a given target each may skip when the nominal saving does not exceed the fee. All of them pay the same realized reading fee. Ties use the [implemented numerical tolerances](../forge/banks.py). Mathematical randomization controls are expectations over moves. They send no physical commands.

## Success criteria

For diagnosis only, reveal the entire true six-move cost matrix and nine noiseless probe predictions for each specimen **during scoring, after commitment**. Keep the support itself unknown. Compute the best fixed choice, the lower and upper bounds for the best lottery and the best deterministic binary question with the same possible zero errors. This retrospective oracle may fall back to the lottery. The difference from the best lottery is a ceiling on the value of information for the tested deterministic bit and fee. Neither oracle selects a reported forecasting method.

The **primary outcome** is worst expected regret. For a fixed specimen and goal, integrate over instrument noise and any random move, then take the worst zero and actual support in the group. For a realized scalar the expected loss is monotone in zero error, so evaluate both endpoints. Average over the 18 goals and then over specimens. Different targets can have different worst cases. Separately report equal support weights and zero offset, actual distance, contact fraction, best-move cost and test frequency.

Compare **corrected protect** to the single best global no-reading method across all nine models and three policies. This comparison has 27 prespecified rivals. Its empirical winner does not range over all possible lotteries on true outcomes. Require at least 1 mm and 10% improvement, strictly positive gains above $10^{-9}$ mm on at least 16 of 24 specimens, a positive lower 95% paired bootstrap endpoint, all programs and all numerical checks. Draw 20,000 whole-specimen multinomial resamples with seed 78221. Keep all actions and supports together. Reselect the global rival inside each draw. Record selection counts. These descriptive bands condition on the archive, simulator and fixed tasks. Each simulation setting is a repeated condition on the same 24 subjects.

Use the same gates descriptively for the other deterministic reading policies, equal support performance, the randomized fallback versus all no-reading alternatives, the free-lottery ablation and the goal-specific average-prior control. No multiplicity-adjusted inference. For the rail repeat all comparisons with the same decisions, withholding information about its presence.

A separate motion question optimizes expected squared position uncertainty at zero offset over all six motions and ten free points. It uses one bit for all six motion forecasts. Compare corrected conditional means against every no-reading method, every other one-bit forecast and all three fixed-support one-bit estimates. Score mean Euclidean error over samples 2 through 160. For these comparisons require in addition no more than 0.25 mm worsening of edge-vector or 100 ms displacement errors and no more than .02 worsening of contact Brier score. Edges here join consecutive scored interior nodes only. Report late error over the final 40 samples, maximum point error per motion and classifications at probability at least .5. Errors are averaged after branch scoring. Motion estimation is a separate trial without a measurement fee.

## Reproduction

Start with a C++17 compiler and MuJoCo 3.1.6 as in the [earlier setup](fixture.md#reproduce). CPU only. No downloaded trajectories, learned checkpoints or previous simulation caches are required.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
make
make -f native/driven.mk driven
make -f native/banks.mk banks
python3 -m experiments.clearance.rig calibration --jobs 2
python3 -m experiments.clearance.run freeze
python3 -m experiments.clearance.run prepare
python3 -m experiments.clearance.run forecast
python3 -m experiments.clearance.run verify
python3 -m experiments.clearance.run simulate --jobs 2
python3 -m experiments.clearance.run score
```

The separate rehearsal uses `python3 -m experiments.clearance.rig practice` plus the calibration library. Add `--dev` to prepare, forecast, verify and score, skipping simulate. Set `--root` to a new directory inside `work/` on all four commands when repeating the rehearsal. Only summaries are released.
