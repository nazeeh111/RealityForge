# When a missing obstacle looks like empty space

**Exploratory simulation.** We designed the check below after inspecting [the original scores](../../offset) and the underlying simulated trajectories. We knew the missing obstacle class. These are the same 24 specimens and responses as in that study. The [new experiment](../../../docs/expansion.md) tests a related method on different objects. No physical recording was used here.

## The information lost in the original measurement

Take each cable and pair its sphere trajectory with its trajectory in empty space. The two readings selected by the nominal mechanical model are identical for 20 of the 24 pairs. The largest absolute difference across all pairs and coordinates is under 0.338 mm. The six subsequent movements differ by **7.003 mm** on average. Their simulated support-contact labels disagree on 40.77% of evaluation frames. See [the paired differences](ambiguity.csv).

At the same sensor zero, errors bounded by 2 mm per reading can make the two states produce a common answer, for example the midpoint of their exact responses. With no other state information, a predictor must then use the same estimate. For true positions $a,b$ and this estimate $p$, the triangle inequality gives $(\|p-a\|+\|p-b\|)/2\ge\|a-b\|/2$. At a frame where binary contact differs, the mean squared probability error is at least one quarter. Under equal weighting of states this gives lower bounds of **3.501 mm** and **0.102** Brier at the shared answers. This is a possible error scenario. The bounds do not describe average performance on the finite noise grid or on other questions.

## A different experiment

We inspected three times on the compression move. Look at the change in point 6 in Y and Z from frame 1 to frame 145. For every original model, take the larger of the two absolute change errors. Test the best fit against a 10 mm limit. The smallest such miss among sphere cases was **35.248 mm**. The largest among 72 familiar cases was **4.469 mm**. With individual reading errors up to 2 mm the change error shifts by at most 4 mm. Hence the test rejects all 24 sphere cases and none of the 72 familiar cases throughout this envelope. The same sufficient rejection test with only Z covers 18 sphere cases and with only Y covers nine. At frame 65 both axes together cover 18. See [the diagnostic table](checks.csv).

We ran three additional nominal sphere models per object, radius 50 mm with centers (0,Y,116) mm at Y = −9, 0 or 9 mm. A stable measurement zero cancels. Combine independent ±2 and 0 mm errors on the four readings in 81 equally weighted ways. On rejection, compare against three ways to use this supplied geometry. With no rejection keep the original paired-study forecast. If no new sphere meets the tolerance, the compatible-set rule also reverts to that original forecast. The other two rules always return a sphere on rejection, even for incompatible measurements.

| Rule on sphere cases | Position mm | Edge mm | 100 ms change mm | Final 40 mm | Contact Brier | Outside 8 mm |
|---|---:|---:|---:|---:|---:|---:|
| Original paired forecast | 8.172 | 4.368 | 4.788 | 13.976 | .362 | 62.0% |
| Always central after rejection | 5.602 | 2.969 | 4.315 | 9.636 | .025 | 33.6% |
| Nearest of three | 5.522 | 2.894 | 4.053 | 9.632 | .025 | 32.3% |
| Mean of compatible positions | 6.269 | 3.186 | 4.144 | 10.611 | .192 | 46.9% |

The nearest choice improved 22/24 specimen means. Cases 015 and 019 worsened. Mean gain 2.650 mm, descriptive 95% paired percentile range 1.868–3.429 mm (20,000 complete-object resamples with seed 7089). Even with the extra models, **963/1,944** sphere answers have no compatible proposal. A forced prediction can be useful for comparing errors while remaining unsuitable for choosing equipment actions. The 0.081 mm gap between central and nearest shows why a strong no-sensing control matters.

The [enclosing boxes](ambiguity.csv) of the three nominal trajectories and all nine earlier trajectories give lower bounds of 7.130 and 6.261 mm for arbitrary pointwise convex mixtures on the sphere cases. These are average distances from truth to axis-aligned boxes in position space. The descriptive interval for the larger library's bound minus nearest error includes zero (−0.104 to 1.552 mm). We cannot exclude other parameter settings or nonlinear predictors.

## Check the result

```sh
python3 -m scripts.check_support
```

This verifies the previous score linkage, noise counts, subsets, all updated metrics and numerical limits. To regenerate, first follow [the paired study](../../../docs/offset-test.md#reproduce) through scoring. In that same checkout use

```sh
python3 -m scripts.support_replay --jobs 2
python3 -m scripts.support_audit
python3 -m scripts.check_support --report work/support-audit --study work/offset/study/results
```

[Timing and instrument checks](quality.csv) cover the 72 new simulation batches. They took 155.19 child CPU seconds plus 7.77 worker seconds in total. The [audit](receipt.json) took another 4.80 CPU seconds after input verification. Earlier calibration and outcome generation are shared with the paired study. [Residuals](shifts.csv), [scores by compatible subset](subsets.csv) and [updates](updates.csv) retain the failures. In the index mask, bits 0, 1 and 2 refer to the negative, central and positive offsets. Mask zero reuses the original paired forecast.
