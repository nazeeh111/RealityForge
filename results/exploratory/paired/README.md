# How much additional measurement noise can erase the advantage?

This is a **post hoc simulation** of matched sensing errors on the 294 previously scored motions. It changes neither the underlying recordings nor the [registered decision](../../sweep). Errors are added to a single extra channel. The initial two poses, prescribed grips, training responses and scored reference are left as recorded. The [earlier sensitivity check](../channel) disturbed just the cycle with one random draw and assumed the true added noise in the correction.

| Added SD per axis | Cycle | Burst | Best static | Static minus cycle | Paired 95% interval | Specimens favoring cycle |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.83 | 3.86 | 7.35 | 3.52 | 2.61 to 4.44 | 11 of 11 |
| 1 | 4.53 | 4.56 | 7.50 | 2.96 | 1.97 to 3.93 | 11 of 11 |
| 3 | 6.06 | 6.09 | 7.88 | 1.82 | 0.83 to 2.74 | 8 of 11 |
| 10 | 9.30 | 9.31 | 9.12 | −0.18 | −0.74 to 0.38 | 5 of 11 |

All distances are in mm. At 10 mm the advantage disappeared against the static oracle. At this level the actual deployable static choice from the original revision calibration scored 9.54 mm. The preload base with cycling scored 9.09 mm. With both the chosen static estimator and estimator family changing, there is no single hardware tolerance established by this comparison.

The 100 ms displacement errors for the revised cycle and best static choice were 4.23 and 5.66 mm at 1 mm, 5.80 and 6.26 mm at 3 mm, and 8.52 and 7.90 mm at 10 mm. The static model was chosen by position for each specimen and random draw. Selecting its site with hindsight is deliberately favorable.

## Matched perturbations

- Use the same four bases as in the [original study](../../../docs/sweep.md). Fit every static address with both a short and a wide history. Fit the cycle and synchronized burst for each base. For the main comparison use the revised hybrid for cycle and burst. The deployed static controls retain the original address and history length selected on calibration.
- Generate eight independent draws per specimen and motion. Draw a Gaussian perturbation for each location, time and coordinate so that two methods observing the same quantity receive the same value. Rescale those common draws to 1, 3 and 10 mm per axis. The estimator never receives other sites from the draw.
- At each noise level estimate a common scalar SD for all filters from a separate simulated stationary sample of 100 XYZ readings per specimen and replicate. Use within-axis sample variance pooled across axes. Fit the correlated difference penalty from [the sensitivity study](../channel). No error magnitude is estimated from a target clip. This idealized procedure cannot identify drift or clock error.
- Average clips within specimen and draw, then draws within specimen, then specimens equally. The intervals use 10,000 paired resamples of eleven specimen means, seed 291121. They describe variation across the small roster. They do not turn noise draws into additional independent objects. The uncorrupted interval uses a fresh Monte Carlo seed. See the [registered estimate](../../sweep/decision.json) and [exact count-weighted check](../manuscript-checks.json) for that comparison.

## Audit and replay

The [compressed CSV](scores.csv.gz) contains only numeric errors and trial, estimator and draw identifiers. All 319,200 rows, including 12,768 nominal comparisons, must be present. The continuous state is projected by the [C++ kernel](../../../native/batch.cpp). Every baseline's unperturbed prediction on every motion must match its sealed original within one micrometre. The first motion of every specimen includes additional direct comparisons to the NumPy projection. The [report script](../../../scripts/matched_report.py) checks the full roster, all static choices, all paired gains and the published summaries.

Run `python3 -m scripts.matched_report` from the repository root for this arithmetic check. To regenerate the simulation after completing the registered study, use one numerical thread per worker and fresh output directories.

```sh
make -f native/batch.mk
python3 -m unittest discover -s tests -p test_batch.py -v
python3 -m scripts.matched --run work/sweep --out work/matched --jobs 4
python3 -m scripts.matched_report --run work/matched --report work/paired-release
```

[Calibration and checks](measurements.json) took 67.86 CPU seconds. The measured replay and scoring sections took 696.80 CPU seconds, excluding some I/O, compression and final aggregation. See the [draw-level results](draws.csv), [specimen means](objects.csv) and [aggregate means](means.csv).
