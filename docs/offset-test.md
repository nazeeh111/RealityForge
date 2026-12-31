# Can two readings disentangle a support from the sensor zero?

The [one-sided rail study](../results/sides) showed that a reading can distinguish two mountings even when an absent rail sends exactly the same signal as one of them. This follow-up includes absence in every model. It introduces a sensor with an unknown constant vertical or horizontal offset. A level difference between two reset measurements cancels a common offset. Can we keep the absolute limits as well and predict the response to other moves?

## Scope and custody

- This is simulated contact, with an unusually favorable shared MuJoCo 3.1.6 model family and exact resets. It is a conditional prediction task. There is no hardware control, physical contact measurement or reconstruction of arbitrary obstacles.
- The [earlier reference collection](sides.md) now supplies 24 older examples with each of three known states in this order. The rail center is 44 mm to the negative side, 44 mm to the positive side, or there is no rail. There are nine trajectories per state and specimen. No earlier object counts as new. The library can include contact indicators. Use only the earlier rehearsal specimen from seed 371 and artificial tests for development.
- Freeze this protocol and the [method](../experiments/offset) before generating new inputs. Draw 24 independent test parameter vectors using seed 6019278. For each, simulate all three states plus a separate stress condition with a sphere instead of either rail. The sphere does not enter forecasting. Its family has been seen in earlier studies. Outcomes are generated only after reissuing and verifying every forecast and question.
- Each predictor can use the same archive, nominal fixture and shape family, two 13-point starting poses, and nine proposed movements. The true material, mounting height, support and responses remain hidden. At most three nominal batches per new specimen are shared. Calibration occurs once. No estimator may fit on a test response. No test branch can see another's measurements. Each diagnostic requires a separate reset.
- Use the first three movements from the preceding study, a compression and two opposed lateral tests. The six [new interventions](../experiments/offset/rig.py) change displacement and reuse half-cosine timing. Score every frame from 2 through 160 after two initial poses, on free markers 2 through 11. The three intervention pairs share symmetry. In the six-dimensional space of proposed grip displacements they are 12.61, 10.72 and 8.00 mm from their respective predecessors. The grip identities, compliance and timing are unchanged. This is a local change in trajectories. Test cases remain independent only at the specimen level.
- Verify full action paths, initial shapes, parameter identities, drive conventions and hashes of forecasts before scoring. Preserve all finite failures. Stop on missing commitments, numerical warnings or malformed traces. Use the [previous clearance and numerical tests](sides.md#what-changes-and-what-stays-known) on all archived, nominal and applicable reference batches, including peak simulated force ≤5 N, sampled depth ≤1 mm, distal error ≤5 mm, acceleration discrepancy ≤0.01 m/s² and positive end-link clearance. Report the sphere separately. Procedural separation on a single machine does not enforce independent custody.

## A common sensor zero

A diagnostic reads the **absolute** Y or Z coordinate of point 6 at 0.65, 1.05 or 1.45 seconds. Choose one of these 18 measurements, or two on different moves along the same axis. For predicted coordinates $x_{qi}$ from world $i$ and readings $z_q$, retain $i$ exactly when

$$
[-B,B]\ \cap\ \bigcap_q [z_q-x_{qi}-e,z_q-x_{qi}+e]\ne\varnothing .
$$

Use $B=25$ mm for the unknown common zero and $e=8$ mm for all per-reading errors combined, including model discrepancy. All three states have the same prior weight. For a nonempty set, issue the arithmetic mean of its position and contact forecasts. Report an empty set as a contradiction. Charge the original three-state mean in that event, with no retry.

For two hypothesized states let $\Delta_q$ be their signed predicted position difference in mm. Put $u=\max_q\Delta_q$ and $l=\min_q\Delta_q$. Their possible measurement sets intersect exactly when $r\le e$, where

$$
r=\tfrac12\max\{(u-l)/2,\ u-2B,\ -l-2B,\ 0\}.
$$

Indeed, the difference of two sensor offsets can be any number in $[-2B,2B]$. It must lie within $2e$ of each difference. The optimal common value is the midpoint of the two extremes clipped to that allowed range. This is a special case of established [bounded-error input design](https://doi.org/10.1016/j.automatica.2014.03.016). The calculation applies only to the listed models and error bounds.

Define the discrepancy between two hypotheses as the root mean squared Euclidean separation of their predicted positions over all free points, evaluation frames and six interventions. The largest discrepancy among pairs still able to give a common reading is the exact worst surviving diameter. Minimize it by exhaustive search. Break ties by lower sum of unresolved discrepancies, larger minimum $r$, then larger sum of radii. Round these ranking values to seven decimals and retain the first tied list in lexicographic query order. Enumerate moves, then increasing time, then Y before Z. Count equality as unresolved with a numerical tolerance of $10^{-8}$ mm on twice the radius. All designs are fixed before observing either answer.

## Models, comparators and evidence

Each estimator predicts all three states.

- **Mechanics** uses the two [nominal rail calculations](sides.md#what-changes-and-what-stays-known) and a third nominal solve with both rails removed. Only the analytic start geometry is inferred for each case. This is the primary model.
- **Empirical** retrieves the nearest earlier grip displacement pair for each program in squared mm, rounded to eight decimals with first-index ties. Carry the earlier residual from linearly interpolated grip motion to the new linearly driven shape. Weight examples by initial shape using the [earlier 10 mm kernel](sides.md#a-transferable-discrepancy), separately for each state. Restore prescribed points and starts. Average the corresponding earlier event labels with those same weights.
- **Blend** averages those two predictions equally, including event probabilities. Contact is total simulated support-normal force over 5 mN on any integration step in the interval. Blended estimates do not enforce contact feasibility.

Cross these models with no reading, one selected reading, nearest model on the same single reading, and a pair selected by that estimator. Also use these two-reading comparators.

| Rule | What changes |
|---|---|
| Matched | Give both other estimators the exact pair selected by mechanics |
| Independent | Same mechanical pair for each estimator, allow a different zero for each reading |
| Difference | Same mechanical pair, allow an unbounded common zero |
| Nearest | Same mechanical pair, select the smallest possible maximum absolute residual over the bounded zero |
| Fixed | Always read Z at 1.05 s on the two lateral tests and apply the common interval rule |

**Strongest single and paired designs.** All single radii can vanish at this offset budget. Each estimator therefore also selects the best single under the interval rule and separately the nearest rule for expected motion accuracy. A further paired design minimizes that same criterion. For each allowed test or pair, simulate the 45 nuisance combinations below on each of the estimator’s own three hypotheses as truth. With equal weights, compute mean Euclidean position error of the resulting survivor mean against the assumed truth over all six interventions. Minimize that score, rounding to seven decimals with first-index ties. No test observations enter this search.

**Direct zero calibration.** In another two-reading design, read the externally known initial position of P6 first, with a 2 mm error bound because the initial geometry is exact here. Read a single diagnostic with the usual 8 mm bound along the same axis after reset. Choose among all 18 possibilities by the expected motion criterion. This rival can use a separate reference for the zero with the same number of scalar values and less diagnostic execution.

Nearest-model controls retain all states within $10^{-8}$ mm of the minimum. They never abstain. For scoring, cross five actual offsets (−25, −12.5, 0, 12.5 and 25 mm) with independent additive errors (−2, 0 or 2 mm) on each reading. Weight the 45 combinations equally and use one answer set for the six interventions. One-reading methods ignore the second error. These are nuisance scenarios, separate from physical specimens. No probability of real sensor performance is implied.

Separately check coverage for **all** offsets in the prescribed interval and every independent measurement error up to 2 mm. For the correct state to survive throughout, the largest absolute model discrepancy on the chosen readings plus 2 mm must fit within 8 mm. For no false state ever to survive, require twice the radius between its prediction and the actual response to exceed 10 mm. The checks concern only the three-state task. The sphere has no correct state in the supplied menu. Report contradiction, ambiguity and mistaken singletons. Apply the continuous checks to the diameter-based one, pair and matched pair and to the fixed design. Report the other methods on the finite grid only. These are diagnostic outcomes, separate from the motion criterion.

## Success criteria

The **primary comparison** is the selected mechanical pair against the best global zero- or one-reading forecast among all three estimators. Equal weight to free points, samples, motions, the three states and then the 24 objects. Require mean position error lower by at least 1 mm and 10%, 16 strict wins by more than $10^{-9}$ mm, a positive lower 95% paired bootstrap endpoint, all numerical checks and no more than 0.25 mm degradation in either adjacent free edge-vector or 100 ms displacement error or .02 in contact Brier score. Count a contact when its forecast is at least .5. Also report mean peak and final 40-sample error. A passing prediction result does not establish robust state identification.

Use 20,000 multinomial resamples of 24 complete specimens with seed 116844, recalculating the best global rival in every draw. Report the same tests descriptively against the best of all other two-reading rules, no readings, identical queries with the other two estimators, the best direct zero calibration, and mechanical mean-optimized, fixed, independent-zero and difference-only controls. For the [moving observation volume](sides.md#one-reading-then-six-different-actions), replace the absolute margin with five percentage points, against all zero/one and separately all other two-reading rules. Repeat for the two rails together, absence only and the separate sphere. No adjustment for multiple comparisons. Each group can have a different winning rival. No change of rule, tolerance, support family or success criterion after observing results.

## Reproduce

Follow the [CPU and simulator instructions](fixture.md#reproduce). Run every command in the same checkout and numerical environment. The archive command regenerates only the 72 historical batches. Skip it when the verified reference folder from the preceding study is already present.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
make -f native/driven.mk driven
python3 -m experiments.offset.run freeze
python3 -m experiments.offset.run archive --jobs 2
python3 -m experiments.offset.run prepare
python3 -m experiments.offset.run nominal --jobs 2
python3 -m experiments.offset.run issue
python3 -m experiments.offset.run verify
python3 -m experiments.offset.run simulate --jobs 2
python3 -m experiments.offset.run score
```

For development use `python3 -m experiments.offset.run practice --dev` and then add `--dev` to prepare, issue, verify and score. Development uses its own practice simulations. Omit nominal and simulate. Use a fresh `--root` inside `work/` to repeat a run. Reserve independent accounts and a secret seed for prospective testing.
