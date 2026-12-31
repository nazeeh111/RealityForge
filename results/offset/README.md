# Two readings with one unknown sensor zero

**The primary motion test missed its 1 mm threshold.** On 24 new simulated cables, the strongest single reading gave 3.879 mm and the proposed pair gave 3.025 mm. The saving was 0.854 mm [0.544, 1.201], with 22 specimen wins. The pair improved tracking with an ideal observation volume. Another estimator used exactly the same readings to obtain **2.939 mm**, at the cost of more unique but wrong identifications.

This test follows a problem in the [one-bit experiment](../sides). A binary answer could separate two rail positions while concealing the absence of either rail. This time **no rail** is a third allowed explanation. We also tested a sphere missing from all three models. The answer can be confidently wrong if the actual fixture is outside that menu.

## Evidence and limits

[The protocol](../../docs/offset-test.md) and [source](https://github.com/nazeeh111/RealityForge/commit/d49ce8f956682b1f0bde02cd6e5974c68c150fc8) were frozen before input generation. The design reused the earlier simulated objects as calibration. It changed the six intervention moves by 8–13 mm in six-dimensional grip displacement space. The grip identities, half-cosine timing, known shape family, reference engine and ideal resets were retained. There was no real instrument or hardware action. The active [editor](../../docs/paired-test.md) uses the same interval intersection with a different objective, the disagreement in extra cost of choosing a move.

Give each method two starting poses, grip commands and the same calibration allowance. It may use at most three nominal simulations per program. Choose one or two diagnostic movements before any response is revealed. After two readings, retain an explanation only if **one common sensor offset** can account for both. Assume a shared offset of up to 25 mm and up to 8 mm additional error per reading, including model error. If every model fails, report rejection and charge the unconditioned mean. Every predicted position and contact probability is scored. The 45 equally weighted nuisance combinations per case change the actual offset and individual measurement errors. They do not increase the number of independent specimens.

The pair minimizes the largest remaining pairwise discrepancy between competing motion predictions. For the nominal mechanical model the selected tests always swept to opposite sides. With one reading the mean worst remaining discrepancy was 14.230 mm. Two reduced it to 3.321 mm under the model assumptions. The realized error depends on whether the predictions fit reality.

## What helped motion and tracking?

| Estimator or control | Error (mm) | Edge (mm) | 100 ms (mm) | Late (mm) | Brier | Outside |
|---|---:|---:|---:|---:|---:|---:|
| No reading | 4.712 | 1.849 | 3.044 | 7.572 | .129 | 45.15% |
| Best single, mean-optimized | 3.879 | 1.567 | 2.929 | 6.052 | .107 | 30.93% |
| Known reset plus diagnostic | 3.540 | 1.459 | 2.881 | 5.390 | .092 | 24.85% |
| Treat offsets as independent | 3.424 | 1.408 | 2.870 | 5.255 | .096 | 23.22% |
| Use just the difference | 3.034 | 1.279 | 2.816 | 4.555 | .088 | 16.02% |
| Two fixed vertical measurements | 3.059 | 1.285 | 2.816 | 4.601 | .085 | 16.97% |
| **Pair, bounded common offset** | **3.025** | **1.275** | **2.807** | **4.535** | **.086** | **15.97%** |
| Pair, mean-optimized | 2.990 | 1.273 | 2.804 | 4.446 | .081 | 15.00% |
| Same pair, nearest fit | 2.939 | 1.257 | 2.829 | 4.363 | .091 | 12.76% |
| Same pair, empirical transport | 7.325 | 2.742 | 3.986 | 9.496 | .109 | 58.79% |
| Same pair, half empirical | 4.692 | 1.793 | 3.025 | 6.440 | .086 | 27.39% |

Unless otherwise indicated, use the nominal mechanics for each placement. Average the six interventions over 159 samples and ten free markers, the three states and then specimens equally. Edge compares adjacent free markers. Late covers the final 40 samples. Brier is the mean squared error of the event probability. Outside counts positions more than 8 mm from an ideal moving probe, for markers 4, 6 and 8 in the final 80 samples. There is no visibility or actuator model.

- **Extra information helped.** The pair saved 1.687 mm [1.099, 2.340] over the best no-reading method, with 24 wins. It saved only 0.515 mm [0.238, 0.844] over reading the exact reset with the sensor first and taking one diagnostic. Optimizing the one-reading control for mean error is consequential because even the widest single-position difference can be concealed by an unknown zero.
- **Pair choice had limited effect.** Preserving a shared zero saved 0.399 mm [0.283, 0.523] over allowing unrelated offsets at the same readings. The gain over subtracting out the common zero was 0.009 mm [−0.039, 0.053]. Fixed opposing measurements were within 0.034 mm. The pass against no reading does not establish that the optimization was needed.
- **Better use of the same data.** The pair saved 1.667 mm [1.284, 2.058] against the best matched empirical or blended predictor. The nearest rule picked the model with smallest maximum residual after optimizing its offset. Against all other two-reading rules the proposed gain was −0.086 mm [−0.177, −0.047], with seven wins.
- **A downstream gain.** The best zero- or one-reading rival for the virtual observation task missed 30.04% of points. The proposed pair missed 15.97%, an improvement of 14.07 percentage points [10.38, 17.83] and 22 wins. It passed the secondary five-point threshold. Nearest fit missed just 12.76%.

Intervals resample 24 complete specimens together with all nested conditions 20,000 times, reselecting the rival within each draw. Results other than the primary comparison are descriptive. No multiplicity adjustment was made.

## When is the model actually identified?

| Condition | Only correct | Only wrong | Several remain | None remain |
|---|---:|---:|---:|---:|
| Pair on three familiar states | 61.70% | 11.76% | 22.50% | 4.04% |
| Nearest on same pair | 79.66% | 19.48% | 0.86% | 0% |
| Pair, no rail present | 66.85% | 0% | 33.15% | 0% |
| Pair, unexpected sphere | — | 66.85% | 33.15% | 0% |
| Nearest, unexpected sphere | — | 99.44% | 0.56% | 0% |

Rates integrate the finite nuisance grid. A separate calculation checks **every** constant zero in the interval and **every** per-reading measurement error up to 2 mm. For the specific responses simulated here, the correct nominal state would always survive in 52 of 72 cable–state pairs, and survive alone in 32. The 8 mm tolerance did not cover the other 20 under every possible error. The certificate is conditional on the numerical responses. It cannot be transferred to future specimens without new evidence.

On the empty fixture the proposed pair reduced motion error from 3.371 to 2.156 mm versus the best single, with 24 wins. On the unmodeled sphere it moved from 9.165 to 8.172 mm. The contact Brier score **worsened** from .242 to .362. No sphere case triggered a rejection. A correct fit to these two measurements is not sufficient evidence that the correct model has been considered.

## Costs and independent checks

All 240 numerical records passed. For new reference motions, the minimum screened end-link clearance was 13.722 mm. Maximum sampled overlap was below 0.414 mm, distal tracking error below 0.749 mm, acceleration discrepancy below 0.000178 m/s² and peak simulated reaction below 1.862 N.

The 72 reused calibration batches originally consumed 135.326 CPU seconds. Input preparation took 0.456 seconds, calibration archive processing 0.434, 72 nominal batches 158.743, issuing 3.008, 96 reference batches 194.944 and scoring 7.693. Simulation costs include child processes. Separate verification, compilation and installation are excluded.

Use `python3 -m scripts.check_offset` to verify [the issued query choices](queries.csv) by exhaustively searching [prediction differences](designs.csv). It reconstructs feasible model sets from differences in the [per-case scores](motion.csv), combines [all subset outcomes](subsets.csv), checks [numerics](quality.csv) and [timings](timing.csv), and recomputes the [frozen decisions](verdict.json) and bootstrap intervals. The three bits of each subset index stand for negative rail, positive rail and absence in that order, starting at the least significant bit. Zero means contradiction, scored at subset seven. [Source and output receipts](receipt.json) · [Reproduction instructions](../../docs/offset-test.md#reproduce).
