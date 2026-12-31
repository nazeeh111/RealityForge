# When is material adaptation insufficient?

The [offset study](../results/offset) revealed a blind spot. A missing support type can give essentially the same two answers as an empty workspace and still change future motion. After looking at those results we tried a different observation during compression, and three spherical supports. **This protocol is a prospective replication of that exploratory analysis in the same simulator family.** The shape class and its approximate location are supplied. The experiment cannot establish autonomous geometry discovery, the necessity of a changing representation or a physical result.

## Freeze and access

Use the [prior numerical setup](offset-test.md), MuJoCo 3.1.6, exact two-frame starts, distant end constraint and reset between all actions. Reuse the 24 earlier specimens with three supports from the [rail study](sides.md) as the only fitting archive. No sphere responses from it. Development uses synthetic unit tests and the old rehearsal case (371). Lock code and this document before generating inputs from seed 15308431, 24 new parameter vectors from [the same population](../experiments/fixture_data.py). No fitting or design changes after release. The public seed supports reproduction. Separation is procedural on one machine.

A forecaster gets the same two 13-point poses, prescribed drives and fitted archive, never the true material vector, support, force label, post-start free poses or other branches' answers. Infer starts within the known analytic shape family. For each case commit all unconditioned predictions, including the nine potential readings, target motions, event probabilities and the index of the disagreement query. Recompute and verify **all** commitments before simulating any held-out responses. Every answer maps to forecasts by a frozen rule. The scoring program checks identities and hashes again. Each cable is evaluated on each of the two rail placements (Y = ±44 mm), no support and a sphere. Sphere center varies by up to 9 mm in each axis about (0,0,116) mm, radius 44–55 mm. The three non-sphere conditions are called familiar. Each branch has a separate measurement. The 24 cables are the independent units.

The [nine commands](../experiments/expansion/lab.py) include compression, two diagnostic sweeps, then six **new** asymmetric endpoint displacement pairs. Time law, grip geometry and permitted contacts follow the earlier study. One diagnostic is used per method. Score all six later moves independently from reset, with the same answer for all six. No parameter fits on intervention outcomes. This tests displacement changes at fixed timing and grip sites. No visual quality claim.

## Observation and decision

Read Y and Z of P6 at tick 1 and again at tick 145 (1.45 s) in compression. Subtract the first reading. A constant offset in each axis cancels. The four scalar readings independently incur −2, 0 or +2 mm errors with equal mass. Average all 81 combinations. Also check continuous errors up to 2 mm. This is a sensitivity analysis, not a calibrated noise model.

An explanation fits if its maximum absolute change residual over the two coordinates is at most 10 mm (plus $10^{-8}$ mm numerical tolerance). The cutoff includes a 6 mm discrepancy allowance. The **revised** rule averages all fitting original explanations. Only if none fit, use the nearest of three supplied sphere explanations. Nearest ties within tolerance are averaged. Count when even this new menu has no fit. Charge the forced forecast in full on these cases. An unsupported forecast does not justify action. The average of predictions need not itself be mechanically feasible.

Let $d$ be the minimum over the three original explanations of the largest absolute coordinate residual without sensor error. By the triangle inequality the original set is certainly rejected if $d>14+10^{-8}$ mm and certainly nonempty if $d\le6+10^{-8}$ mm. These sufficient checks concern the measured response in each particular scene, conditional on the stated error bounds. A separate detection criterion requires at least 20 of 24 certain rejections on the sphere and 66 of 72 certain acceptances elsewhere, plus the numerical checks. A contradiction does not identify its cause. Also report the minimum change residual over all six familiar solves and over the three whole nominal-to-stiff segments. The maximum of signed affine components is minimized at an endpoint or an intersection of two components. Apply the same 14 mm rejection threshold to each minimum. Separately measure paired sphere-minus-absent displacement and sphere contact frames on every intervention, including zeros.

## Matched controls

Each rule may use up to six nominal forward batches per specimen, each with nine actions, and the same offline archive and four scalars. We compute nine distinct batches once for all rules. The original three use the [nominal rail-study parameters](../experiments/sides/rig.py) and one of the familiar supports. Retuning adds three more with the same supports and a second material and thickness setting at the population extremes (linear density 0.07, joint stiffness $10^{-1.5}$, drag 0.00023, radius 6 mm). Expansion spends those three solves on spheres with nominal material, radius 50 mm and centers (0,Y,116) mm at Y = −9, 0 or +9 mm. This is an explicit prior. No test shape or radius regression. The earlier empirical transfer and equal blend use the [same method](offset-test.md#models-comparators-and-evidence) on all nine changed programs.

Unless indicated, a set rule averages all compatible models or the closest if empty. All forecasts average positions and event probabilities separately.

| Rule | Decision after the same question |
|---|---|
| original, closest, updated | Original three, respectively unconditioned mean, nearest or set |
| stiff, material | Original plus material variants, nearest or set |
| fallback | Keep the original set whenever compatible. Otherwise use the nearest of the three stiffer variants. This matches the revision decision rule. |
| interpolate | For each familiar support fit the mixing fraction of its nominal and stiffer **responses** by ordinary least squares on Y and Z, clipped to [0,1]. Use zero for identical signals. Take the least residual squared, rounded to eight decimals with first-index ties (negative rail, positive rail, absent). Mix both motion and contact with that fraction. This interpolates outputs without another solve. |
| empirical, hybrid | Set rule for each transferred estimator over the three familiar states |
| pooled, pooled_set | Always offer all three original and all three spheres as a fixed menu, nearest or set |
| center, cautious | On rejection of the original three, always use the central sphere, or average compatible spheres and revert to the original mean if none fit |
| unconditional, sphere_mean | Always predict the central sphere, or always the equal mean of all three spheres. Use no reading. |
| sphere_fit | Always use the nearest sphere according to the same two change measurements |
| vertical, lateral | Revised procedure using only Z or only Y |
| early, middle | Revised procedure at 0.65 s or 1.05 s |
| disagreement | Revised procedure at greatest original predicted YZ squared separation of any pair across the three moves and three times. Round to seven decimals and resolve ties by move then time. |

## A prediction limit independent of the selection rule

Give an oracle the answer at every marker and instant, and allow a different convex combination of the six non-sphere calculations at each one. Repeat adding the three empirical and three hybrid calculations. In both cases, for prediction errors $v_i$ relative to the true position, the distance of zero to their convex hull is a lower bound on the error of any such mixture. Compute the distance to the enclosing coordinate box and improve that lower bound using

$$
 \left\|\sum_i w_i v_i\right\| \ge \min_i u^\top v_i,\quad
 w_i\ge0,\quad\sum_i w_i=1,\quad \|u\|\le1.
$$

Start at the average error. For eight steps use its direction as $u$, move towards the minimizing vertex by the fraction minimizing squared norm along that segment, and keep the largest lower bound. The final feasible mixture supplies a separate upper bound on the oracle error. No convergence assumption. Average pointwise bounds. An error below the lower bound would rule out even oracle reweighting of these specific stored responses. It cannot rule out other material solves, extrapolation, or an unrestricted direct predictor. This oracle is descriptive and has no role in selection.

## Decision and accounting

**Primary** is mean 3D position error on the sphere, revised vs the strongest global original-family control among original, closest, updated, stiff, material, fallback, interpolate, empirical and hybrid. Lower is better. Require a reduction of at least 1 mm and 10%, at least 16 wins exceeding $10^{-9}$ mm, lower 95% paired bootstrap endpoint above zero, and no deterioration exceeding 0.25 mm on either edge or displacement, or .02 on contact Brier score relative to that control. Require all [numerical checks](offset-test.md#scope-and-custody) on the archive, all nominal batches and all four reference branches. Retain all finite failures and stop on missing or malformed batches. A stopped study cannot pass.

Average equally over free points 2 through 11, frames 2 through 160, six actions, errors, conditions within group and finally objects. Use errors in adjacent free edge vectors and 100 ms displacements, last 40 frames, and mean over movements of the peak position error. Contact is summed simulated support-normal force over 5 mN on any substep, threshold .5 for counts per motion. The camera proxy is the fraction of positions of P4, P6 and P8 in the final 80 samples more than 8 mm from prediction.

Use paired percentile intervals with 20,000 multinomial resamples of whole objects, seed 841017, reselecting the best global comparator in each resample. Apply the same tests **descriptively** to the three familiar states together and all four together, to parameter adaptation alone, the matched fallback, the better of the two sphere priors without sensing, the nearest unconditional sphere fit, the two fixed expanded menus, center, cautious, the two single-axis alternatives, the two earlier times and disagreement. For camera against the original family and expanded menus substitute a five percentage point margin. Report paired intervals for the mean lower bound minus revised error. No adjustment or confirmatory claims for secondary analyses. Gains against the smaller menu alone cannot establish a benefit over specifying a broad model at the outset.

## Reproduction

Follow [the offset history setup](offset-test.md) for the MuJoCo 3.1.6 driven executable and shared archive, then from the repository root run

```sh
set -e
for stage in freeze prepare nominal issue verify simulate score
do
    python3 -m experiments.expansion.run "$stage" --jobs 3
done
python3 -m scripts.check_expansion --report work/expansion/test/results
```

For rehearsal use `practice --dev` then `prepare`, `issue`, `verify` and `score` each with `--dev`. Keep private motion, parameter and instrument files in `work/`. Public summary checks can verify the finite decision rules and arithmetic. Establishing the underlying distances and numerical diagnostics requires rerunning the instrument.
