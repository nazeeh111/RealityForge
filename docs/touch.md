# Can a single bit help decide how to handle an unfamiliar cable?

## Scope

This is a **new simulation test**. No human or hardware trial is involved. In the [earlier hidden-support test](fixture.md), a planner that expected to gain from a measurement often chose a worse move in the reference simulator. A large predicted difference between models can coexist with much larger errors shared by those models. Here we ask whether previous paired interventions can correct this failure when both the cable and the set of available moves change.

We give the predictor the complete proposed grip programs, two reset poses, a nominal support menu and an archive of earlier simulated motions. It has to propose one physical reading, a threshold and a response to **either** side of that threshold. The owner will generate separate simulated trajectories after the plans and forecasts have been committed. The same reset condition holds before a test action and before its probe. We ignore instrument, reset and probe costs and risks. These probe motions would need a separate physical feasibility check before hardware use.

## Data and custody

- Reuse only the twelve synthetic specimens used for testing in the earlier study, now an archive for a new cohort with free space, the plane and the sphere, from the frozen [source](../experiments/fixture_data.py). Use the initial geometry, commanded trajectories, simulated positions and contact flags. The labels of the three training supports are available. Withhold the rail from the fitter, although its family has appeared in earlier research here. Development may use the earlier demonstration seed 371 and one specimen. No such specimen enters this score.
- Freeze the full method and this protocol before starting the new cohort. Draw 24 new independent parameter vectors with seed 934817 from the earlier generator. Cross each with all four conditions. Evaluate free space, plane and sphere as the primary population in equal shares. Evaluate rail separately as an out-of-menu stress test. The draws, program timing, and stiffness and friction families come from one simulator. An archive obtained from this simulator is an advantage.
- Repeat the three earlier diagnostic movements. Replace the six possible interventions with [six different pairs of grip displacements](../experiments/touch/run.py), all spanning 1.6 s. The new drives use the same smooth time envelope and correspond to the earlier moves by index. These are related changes in action. There is no claim of generalization to arbitrary time laws. Use the same 13 landmarks, hold the first span, prescribe the distal command and exclude all three driven points from position scores.
- Save only initial shapes and boundary commands for the predictor. Keep every possible motion, question, threshold and response independent of test simulation files, support labels and material properties. Save selection data, weights and digests of both response branches including all contact probabilities before simulating any of the 864 new trajectories in either integration condition. The scoring replay rebuilds the forecasts from the same inputs and requires exact agreement with every commitment. This is procedural separation on one host. Use the same numerical environment and one numerical thread. Generating the seed is deterministic. Independent custody requires a second operator.

## Two ways to drive the same geometry

In the earlier reference, a 0.1 kg proximal span translates on three dynamic slides. At every substep the instrument overwrites the root position and velocity before advancing. This gives the commanded position at samples, but acceleration can still respond to forces during a step. The distal point is coupled to the command by a compliant constraint. Measured tracking at frame boundaries cannot establish an ideal clamp.

The primary [driven reference](../examples/mujoco/driven.cpp) keeps the same geometry and distal attachment. It uses the continuous half-cosine path at both grips. It sets proximal position and velocity from that curve and adds inertia $J=10^4$ kg to each translating slide. In MuJoCo a joint [armature](https://mujoco.readthedocs.io/en/3.1.6/XMLreference.html#body-joint) adds generalized inertia. We add $J\ddot r$ to that slide's applied force for the prescribed root coordinate $r$. This gives a finite penalty proportional to acceleration error. At every substep record the largest absolute component error between desired acceleration and both the engine acceleration and the change in velocity divided by the integration step. The root is still reset at every substep. The large inertia is numerical. It is not a measured mass or an exact servo.

Run the [previous reference](../examples/mujoco/fixture.cpp) on all the same commands and the same reset geometry as a sensitivity analysis. It interpolates commands linearly within each sample. This changes both drive enforcement and interpolation. The twelve earlier specimens supply two calibration banks. The first uses their original actions and positions under the earlier convention. Before this new test, we rerun those same earlier programs on those same twelve objects with the driven base. The second bank is the primary training source. This choice followed a development check that found materially different interiors despite similar endpoint tracking. In both conditions use MuJoCo 3.1.6, 20 substeps per 10 ms interval and a new simulation reset for every movement. Neither arm estimates a clamp reaction. Report the average position difference on free points between these two numerical references and the fraction of time bins where their contact labels differ.

## Candidate worlds

Use the [C++ position solver](../native/solver.cpp) under the earlier nominal support settings at six fixed bend rates per support to obtain a conditional mean $F_h$ for each hypothesis $h$. For each archived specimen $i$, let $Y_{ih}$ be its simulated response to an earlier program under the driven convention and $F_{ih}$ the corresponding nominal estimate. The primary candidate worlds are

$$
X_{ih}= F_h + (Y_{ih}-F_{ih}).
$$

Use all 36 alternatives with equal weight and reset the driven values to the new commands. Eliminate residuals at the two initial samples. Positions and residuals refer to the original time index. The earlier actions and the new actions may produce different contacts. Treat the corresponding archived event sequence only as a hypothesis. This model transfers an observed discrepancy within the same simulated support family. It neither refits hidden material coefficients nor enforces equilibrium in the averaged trajectory.

Compare the following arms for every probe budget.

| Key | What it transfers |
|---|---|
| `corrected` | Per-support mechanical response plus the matched archived error |
| `empirical` | Linear interpolation of grip motion on the new starting pose plus the archived error of that same interpolation on the old pose |
| `half` | Average the two proposed positions before computing costs |
| `shared` | Add the mean mechanical change relative to the empirical transport across all three supports, preserving the support-specific recorded differences |
| `earlier`, `earlier_empirical` | Repeat the corrected and empirical methods using the older instrument for the training examples |
| `mechanics` | Only the 18 uncorrected physical trajectories. Use predicted geometric contacts as proxy events |
| `none`, `plane`, `ball` | Retain the twelve corrected worlds for just that support |

The fixed-support estimates share the same computation but have fewer possible explanations. A win over those controls would support representing the uncertainty about obstacles for this prior. It could not prove that the implementation must change the simulator graph. Transfer arms within each training bank use that bank’s same flags at a given archive address and action. A flag means that the sum of positive support-normal forces exceeded 5 mN on at least one substep in a 10 ms interval. It does not measure contact duration. An independent diagnostic checks how often the archived flags disagree with nominal plane or sphere intersection by the predicted polyline thickened by 4 mm. Geometric contact is a weaker proxy. We score probabilities of the reference event, not force magnitudes.

## Information and policies

The detector returns the sign of a displacement minus a chosen threshold after adding independent uniform noise on $[-6,6]$ mm. The 81 possible displacement measurements combine the three calibration moves, samples 65, 105 or 145, landmark 3, 6 or 9, and one Cartesian component. Each displacement is measured relative to reset sample 1. A planner can name only one reading for the intended task. The software evaluates expectations over possible answers analytically. No extra scalar contact or shape observation is supplied.

Write $w_i$ for the prior weight of each world and $p_i$ for its predicted probability of answering yes. The comparator threshold $b$ and candidate noiseless reading $z_i$ give

$$
p_i=\operatorname{clip}(1/2+(z_i-b)/12,0,1).
$$

For action cost $C_{ai}$, the anticipated risk given a choice of question is

$$
\min_a\sum_i w_i p_i C_{ai}+\min_a\sum_i w_i(1-p_i)C_{ai}.
$$

Use the six new options. Each target-specific trial receives its own reset and one question. We compare four rules. **None** chooses the minimum prior mean. **Task** chooses the probe and the two actions minimizing the risk above. **Blind** selects a single question minimizing mean risk across the 18 possible goals before learning which is requested, separately for each contact penalty. Both responses may still depend on the revealed target. **Motion** reuses one common question designed to reduce expected squared positional uncertainty across all six motions. With trajectory vector $Y_i$ of free positions after the start, weighted mean $\bar Y$ and $p=\sum_i w_i p_i$, maximize

$$
\frac{\left\|\sum_i w_i p_i(Y_i-\bar Y)\right\|^2}{p(1-p)}
$$

with zero gain at degenerate branches. We divide the score by the number of scalar trajectory features before rounding. Under either loss, the minimized risk is concave in a threshold interval where every $p_i$ is affine. It suffices to test each of the $z_i\pm6$ knots. Use equal priors, earliest array order on ties after rounding design scores to ten decimal places and the prior for an answer of probability below $10^{-12}$. The motion comparison uses the motion question or no measurement. For each answer issue the corresponding conditional mean position and mean contact indicator across the possible worlds.

## What constitutes improvement?

Each target asks to move a point at node 4, 6 or 8 by ±65 mm laterally, retaining its starting X, at absolute height 90, 155 or 235 mm. The main cost in mm is the average 3D distance over the last 20 samples **plus 30 mm times the fraction of those intervals containing a contact flag**. This explicit exchange rate describes a task preference. Also report the same decisions redesigned for distance alone. For each simulated world and goal, subtract the cost of its best actual action from the expected cost of the committed rule using the actual probe's two outcome probabilities. Average equally over all 18 targets, three primary supports, then the 24 specimens. Keep the late penalty separate from physical distance.

The **primary comparison** asks whether the corrected, task-specific one-bit policy reduces this contact-penalized regret against the best global no-bit planner among all ten arms. Require at least 1 mm and 10% lower regret, at least 16 of 24 specimen gains exceeding $10^{-9}$ mm, lower endpoint of a paired 95% bootstrap interval above zero, all outcomes present and the distal grip staying within 5 mm of command at all frame boundaries. Require both substep root acceleration diagnostics to stay within 0.01 m/s² in the driven reference. Apply the tracking and acceleration guards separately for the three primary support types together and for the rail. The earlier instrument has only the tracking guard. Resample whole specimens, keeping nested supports, targets and programs together. Re-select the global rival inside every draw. Use 20,000 multinomial resamples with seed 44711. Report how often each competitor wins the resampling. Percentile intervals are descriptive sensitivity bands conditional on this simulator and fixed archive. Rival ties make the minimum nonsmooth. No population inference for physical objects follows.

Use the same thresholds descriptively for a stronger comparison with all other one-bit rules, for distance alone, and for knowing the goal before probing versus the blind planner. The motion-question contrast also changes the design objective. Compare the two training banks with all other features of the corrected policy fixed, keeping the target reference unchanged. Each forecast uses at most one archive. There is no adaptive choice between the two after seeing new responses. No additional multiplicity-adjusted claims. For the motion test average the expected free-point errors over samples 2 to 160 and all six interventions. Compare the corrected motion bit to all no-bit estimates, to all other motion-bit estimates and to the three fixed supports. Require in addition no increase above 0.25 mm in edge-vector or 100 ms displacement error, or above 0.02 in contact Brier score. Report late errors, peak errors, false alarms and misses. Brier score is the average squared difference between assigned probability and observed binary event. Position errors use Euclidean distance. Integrate errors over the sensor noise after computing the scores for each branch.

Stop on a nonfinite simulator trace, missing action, integrity failure, or integration warning. Preserve the failed run and do not substitute another specimen. Incomplete experiments cannot pass.

## Reproduction

Build the [reference instrument](fixture.md#reproduce) with MuJoCo 3.1.6. Reuse the earlier `work/fixture` oracle outputs or run the earlier generator. No earlier test-set forecasts, fitted parameters or camera clips are needed. Use an unused destination. The following commands are run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
make
make -f native/experimental.mk build/fixture MUJOCO="$PWD/work/mujoco"
make -f native/driven.mk driven MUJOCO="$PWD/work/mujoco"
python3 -m experiments.fixture_run generate --run work/fixture
python3 -m experiments.touch.library --jobs 2
python3 -m experiments.touch.run freeze
python3 -m experiments.touch.run prepare
python3 -m experiments.touch.run predict
python3 -m experiments.touch.run verify
python3 -m experiments.touch.run simulate --jobs 2
python3 -m experiments.touch.run score
```

Skip earlier generation on reuse. The library command reruns 324 trajectories on the old calibration subjects only and keeps verified files when repeated. To exercise the separate development lane, add `--dev` to each of the five post-freeze commands. A new toolchain must rerun prediction and scoring together. Inputs, sealed policies, simulated motions and individual decisions stay in the local work directory. Only simulator summaries and code are intended for distribution.
