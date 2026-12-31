# One reading can locate the support better than an earlier correction

**One binary measurement cut motion error by 36% when either of two rail positions was possible.** On 24 simulated specimens, the best forecast without a reading averaged 4.818 mm. Retaining both placements and using one answer for all six unseen moves reached **3.088 mm**. This passed the primary test. Given exactly the same reading, **the mechanical model alone did better at 2.878 mm**. And when the rail was absent, the proposed update hurt prediction.

These tests use MuJoCo 3.1.6. There was no physical sensor. We supplied the nominal fixture, shape family and a reflection symmetry. Both placements fit one fixed graph with a parameter for location. The experiment measures the value of sensing under placement uncertainty. It does not demonstrate discovery of an unknown obstacle, an advantage over a fixed graph or superiority to another laboratory's system.

## What the predictor knew

[The method and criteria](../../docs/sides.md) were [committed](https://github.com/nazeeh111/RealityForge/commit/cfcd187f096a4b8aa64847c2589b06165b65e02b) before any new input was generated. Earlier examples comprised 24 cables with the rail 44 mm to one side. Each new cable had two possible mounts, 44 mm to either side, and a separate no-rail test outside the model. Material coefficients and mount height varied. We provided two starting poses, proposed grip paths and the assumptions needed for nominal simulation. Each model could run the two nominal placements. The full method reflects a retrieved discrepancy from the old archive and weights matches by initial shape.

Eleven methods each issued four forecasts. They used no reading, a fixed diagnostic with their own cutoff, a diagnostic chosen by each estimator, or the exact same test and numerical cutoff selected by the full method. All thresholds, weights and response branches were saved before generating the 648 reference trajectories. An interruption during forecasting left eight finished commitments. Their bytes stayed unchanged through restart and scoring. All 24 were reproduced at evaluation.

One answer compares the displacement of point 6 with a threshold after a diagnostic action. Integrate over uniform noise of ±6 mm. The physical system is reset for each move. Positions are averaged over 159 samples at ten free points, six new interventions, both placements and then 24 independent specimens. These are new displacements with familiar timing. Three left-right pairs share the same time profile.

## Where the improvement came from

| Predictor | Reading | Position (mm) | Edge (mm) | 100 ms change (mm) | Late (mm) | Brier | Outside 8 mm |
|---|---|---:|---:|---:|---:|---:|---:|
| Mechanical | None | 4.818 | 1.758 | 2.975 | 7.766 | .129 | 50.87% |
| Full correction | None | 4.908 | 1.800 | 2.973 | 7.998 | .128 | 51.62% |
| Average placements before sensing | Fixed | 4.872 | 1.846 | 2.962 | 8.108 | .118 | 52.88% |
| Full correction | Fixed | 4.024 | 1.605 | 2.902 | 6.430 | .102 | 28.59% |
| Empirical transport | Own choice | 8.339 | 2.924 | 3.806 | 11.949 | .166 | 74.56% |
| Shared adjustment | Own choice | 6.655 | 2.587 | 3.627 | 9.765 | .128 | 64.94% |
| Copy original discrepancies | Own choice | 3.692 | 1.544 | 2.978 | 5.773 | .123 | 20.88% |
| Uniform weighting | Own choice | 3.052 | 1.333 | 2.797 | 4.488 | .080 | 12.38% |
| Mechanical | Own choice | 3.030 | 1.303 | 2.715 | 4.460 | .089 | 13.61% |
| Full correction | Own choice | **3.088** | 1.355 | 2.753 | 4.642 | .082 | 13.09% |
| Omit vector reflection | Matched | 3.093 | 1.365 | 2.803 | 4.602 | .081 | 13.44% |
| Mechanical | Matched | **2.878** | 1.260 | 2.675 | 4.201 | .081 | 11.66% |

Late covers the last 40 samples. Brier is the mean squared error of the interval contact probability. The final column checks whether an ideal spherical observation volume centered on a predicted point misses the actual position. It covers points 4, 6 and 8 individually during the final 80 samples. It does not model visibility or hardware motion.

**The primary saving was 1.731 mm [1.326, 2.101]**, with 21 wins. Against the best model that fixed one placement or averaged placements before sensing the saving was 1.784 mm [1.365, 2.105] with 22 wins. Reselecting the best rival in each of 20,000 paired specimen resamples accounts for changes in the winning method. Intervals describe this simulator and archive. Secondary comparisons have no multiplicity correction.

**A different estimator could use the same bit better.** The full estimate lost to matched mechanics by 0.210 mm [0.097, 0.315], with only six wins. Against all other independently chosen or fixed one-bit rules the gain was −0.058 mm [−0.447, 0.029]. Its own fixed diagnostic was 0.936 mm worse, below the 1 mm threshold. On 21 of 24 specimens the chosen sensor read vertical displacement at 1.05 s during a lateral sweep. This is a description of the choices, not a new rule.

**Reflection needs a control.** On the opposite rail the new estimate improved on copying all original discrepancies without changing addresses, weights or signs, from 4.606 to 3.166 mm. But the paired gain over changing only the sign of the lateral residual under an identical reading was 0.005 mm [−0.041, 0.052]. The change to the entire transfer rule cannot be credited to that sign alone.

**Motion and contact differ.** The proposed method gave 39.90 expected correct detections, 6.06 false alarms and 8.51 misses per 159 intervals. Matched mechanics gave 41.82, 6.28 and 6.59 respectively. For the observation volume the strongest no-reading method fixed the negative mount and missed 41.60% of points. The proposed 13.09% missed rate saved 28.51 percentage points [22.87, 32.98], with 24 wins. Another one-bit policy reached 12.38%. The best position and observation policies need not coincide.

## A missing alternative can make sensing harmful

| Actual rail | Best no-reading forecast in this subset | Full update | Mechanical, identical reading |
|---|---:|---:|---:|
| Earlier side | 2.777 | 3.009 | 2.828 |
| Opposite side | 2.802 | 3.166 | 2.928 |
| Absent | 4.075 | 4.773 | 4.702 |

Each row selects its own no-reading winner. The first two winners always guess the correct side in their respective subsets. They cannot both be used when that side is hidden. With the rail absent the update made motion worse for 23 of 24 cables, raised the 100 ms error from 2.941 to 3.221 mm and predicted 46.05 false contact intervals per action. Every answer changes weights only within the two offered placements. It cannot create the missing hypothesis.

## Checks, cost and reproduction

All 168 numerical records passed, including history and nominal solves. For the 72 new reference batches the minimum screened clearance was 14.476 mm. The maximum sampled depth was 0.6081 mm, distal error 0.7162 mm, peak normal force 1.9264 N and acceleration discrepancy 0.000163 m/s², rounding up. On one [development cable](crosscheck.csv), directly moving the rail in the simulated scene reproduced the reflection construction on all nine programs. The maximum difference was zero in positions and reactions, with zero changed event intervals.

Process CPU seconds on the shared machine, including child simulations where applicable, were 48.441 for the reused rail archive, 45.254 for its nominal counterparts, 0.199 for input preparation, 0.499 for loading the library, 99.975 for all new nominal predictions, 7.393 for issuing all alternatives, 135.326 for reference generation and 20.392 for reissuing and scoring. The archive cost is already part of the earlier study. Excludes installation, compilation, development, interrupted work, separate audits and final report writes.

Run `python3 -m scripts.check_sides` without a simulator to recompute the comparisons. To regenerate trajectories follow [the instructions](../../docs/sides.md#reproduction). For the additional development check, run `python3 -m experiments.sides.rig practice` and then `python3 -m scripts.rail_crosscheck` once with a fresh output path.

[All motion summaries](motion.csv) · [Quality checks](quality.csv) · [Timing](timing.csv) · [Comparison criteria and intervals](verdict.json) · [Commitments](receipt.json)
