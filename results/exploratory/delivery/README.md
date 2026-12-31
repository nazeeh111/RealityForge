# Prediction with missing marker readings

**One receiver matched the error of separate fits for known failed markers.** Across 294 previously scored recordings, removing each eligible marker in turn gave **5.309 mm** with the arrival-aware estimator and **5.311 mm** with advance refitting. After nine cycles of history the largest coordinate difference was below $8\times10^{-15}$ m. This is an algebraic equivalence under this fit. It saves refitting for the observed failure pattern. It does not show better physics.

**Evidence is retrospective.** All 11 specimens and all 294 motions are from the [earlier cycling study](../../sweep). The measurements are scheduled subsamples of tracked positions. Delay, loss and added noise are simulated. The offline tracker may itself have used more markers or later frames. No new acquisition, physical sensor or hardware speed claim is involved. [Try the interruption in the editor or run the receiver](../../../docs/delivery.md).

## What happens when readings go missing?

Keep the same four measured grip positions through the current tick, original eight calibration takes, mechanics, projection and mask of never-sampled markers. A full 500-sample trial has 497 possible readings. Score all 498 output samples, including the first before a reading can arrive. The original strict cycle projects that first estimate twice. Every timed method uses the grip-only estimate whenever its usable history is empty. All use identical measurements. A late packet can affect an estimate only at or after its declared arrival.

| Synthetic change to the log | Zero | Hold | Interpolate | Restricted fit | Best alternative minus restricted, 95% interval |
|---|---:|---:|---:|---:|---:|
| No change | 3.828 | 3.828 | 3.828 | 3.828 | 0 |
| 20% random loss | 7.940 | 4.676 | 4.568 | 4.458 | 0.109 [−0.132, 0.377] |
| 50% random loss | 12.000 | 6.718 | 6.463 | 6.218 | 0.244 [−0.414, 0.978] |
| Four half-second outages | 8.960 | 8.141 | 8.046 | 8.100 | −0.055 [−0.585, 0.508] |
| Second site missing throughout | 8.711 | 8.711 | 8.711 | 5.501 | 3.211 [1.670, 5.026] |
| 20% loss, 1–5 ticks of delay | 14.297 | 6.249 | 6.194 | 5.831 | 0.362 [−0.310, 1.118] |
| Same delay and loss, 3 mm noise per axis | 11.681 | 7.517 | 7.494 | 7.734 | −0.239 [−0.503, 0.074] |

Position error in mm, averaging motions within specimen then giving each specimen equal weight. Grips alone scored 15.459 mm. The intervals resample whole specimens 20,000 times, seed 890415, and reselect the best alternative in each sample. These are descriptive summaries conditional on the chosen disturbances. There is no multiplicity adjustment.

The zero control sets an unavailable residual to zero. Hold uses an earlier available residual at the same marker. Interpolation uses the closest available residuals bracketing the missing slot, or the available end when only one exists. Both observations must already have arrived. All methods use at most nine cycles of history and revert to grips alone if no selected feature slot is available. The restricted fit solves for the available inputs using the calibration matrix. It never adds a synthetic measurement to the log.

Missing the second site removes every reading at that address. Temporal controls then agree with the zero control. We therefore added stronger spatial and advance-refit comparisons for **every** site. This extension was chosen after inspecting the earlier comparison.

## One unavailable marker at a time

There are 46 possible site failures across 11 specimens, producing 1,302 motion and failure pairs. The cable is reset to the recorded start each time. Each history addresses the remaining points at the original scheduled times. No method reassigns the lost slot. Average within each motion and failure, then over motions, site choices within a specimen and finally over specimens.

| Method | Position | 100 ms change | Edge vector | Final second | Peak |
|---|---:|---:|---:|---:|---:|
| Zero residual | 7.151 | 5.266 | 4.827 | 8.032 | 42.279 |
| Spatial interpolation along the graph | 5.972 | 4.717 | 4.159 | 6.611 | 36.792 |
| Separate refit knowing which marker fails | 5.311 | 4.289 | 3.633 | 5.745 | 33.119 |
| Restricted fit at each tick | 5.309 | 4.287 | 3.633 | 5.745 | 33.098 |

The spatial control extends surviving residuals along the cable graph, weighted by inverse link length and fixed at zero on grips. The advance fit removes every column for the failed marker from the calibration objective. The restricted fit improved position over spatial interpolation by 0.663 mm [0.354, 1.016], winning on ten specimens. Its 0.00145 mm difference from refitting occurs during warm-up, when some pre-acquisition slots are guaranteed zeros. Mean trigger regret was 71.639 mm for both. Recovered coordinates do not guarantee an accurate decision.

**Limits.** Delay with added noise favored temporal interpolation in mean position and peak error. Under delay alone, its peak was 41.791 mm against 44.551 mm for restriction. Partial coverage of earlier frames, a nonstationary missingness process and errors in the available positions remain concerns. No method reconstructs true contact force here.

## Timing and checks

The timed comparison used 17.471 CPU seconds for mechanical fitting, 0.299 for the readouts, 0.523 for the inverse matrices, 9.080 for shared rollouts and 78.153 for the estimator comparisons. The missing-site extension separately used 17.682 for calibration, 0.533 for shared readouts and matrices, 1.408 for all per-site fits and graph extensions, 9.119 for shared rollouts and 44.324 for replay. Preparation, scoring and phase counts are in [timing.csv](timing.csv) and [site_costs.csv](site_costs.csv). These are process totals, excluding installation, development, separate prefix checks and reruns. The original timed analysis was repeated after restoring the exact source of an earlier noise check. Every comparison row reproduced byte for byte.

Run `python3 -m scripts.check_delivery` for a local audit with NumPy. It reconstructs delivery and loss counts, verifies the per-trial and per-site inventories, cross-checks the repeated second-site failure, and recomputes all aggregates and paired intervals. To rerun, start from the [original prepared inputs](../../../docs/sweep.md) including the separately stored comparison recordings. Use the same checkout and numerical environment. The final command writes a fresh comparison under `work/`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
make
python3 -m scripts.delivery_stress --jobs 2
python3 -m scripts.lost_site
python3 -m scripts.check_delivery --assemble work/recomputed-delivery
```

The first two Python commands accept `--resume` for a partial run. Never reuse a run after changing its inputs, code or numerical environment. The [sequence scores](sequences.csv.gz), [missing-site scores](sites.csv.gz), [delivery counts](events.csv), [per-specimen means](objects.csv), [averages](means.csv) and [audit summary](summary.json) contain no marker tracks or fitted coefficients.
