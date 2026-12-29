# Sensitivity of the cycle to measurement errors

This is a **post hoc intervention on the sensor data**. All 294 underlying actions and scored trajectories remain the registered recordings. The errors added to the single transmitted coordinate triplet are synthetic. The measurements of actual hardware noise, drift, occlusion and timeliness needed for a deployment decision remain unknown.

## What changes?

| Assumption about the added channel | Mean position error | 100 ms motion error |
|---|---:|---:|
| Original readings | 3.83 | 3.21 |
| Noise at 1 mm per axis | 4.48 | 4.68 |
| Noise at 3 mm per axis | 7.45 | 9.60 |
| Noise at 10 mm per axis | 20.59 | 28.98 |
| Constant 5 mm offset in x | 6.42 | 3.24 |
| 10 ms additional delay, unreported | 5.95 | 4.69 |
| 30 ms additional delay, unreported | 12.62 | 9.50 |
| Hold the last report after dropping 5% | 4.96 | 5.45 |
| Hold the last report after dropping 20% | 8.77 | 11.72 |

All results in mm use equal specimen weight. On each motion, a seeded vector of independent standard normal deviates is scaled to the three noise levels. Delay replaces the scheduled marker value with its own earlier position, stopping at pose 1. It simulates an unnoticed timestamp error. The registered 100 ms delay instead uses the correct age and refits its response map. Drop trials use a common set of uniform deviates to generate nested masks. Hold the last value of that **site**, initially the second starting pose. The production log reader rejects gaps. It never performs this imputation silently.

## Noise-aware fit

For a given output phase, write $u=[a_0,a_1,a_3,a_8]$ for the scheduled historical readings after subtracting their respective predictions in the rotating frame. Multiplication by a fixed block difference matrix $T$ gives the deployed features $X=uT=[a_0,a_0-a_1,a_1-a_3,a_3-a_8]$. For independent mean-zero isotropic added noise with per-axis standard deviation $\sigma$, its averaged feature covariance is $\sigma^2 Q$. Here $Q=T^\top\operatorname{diag}(p)T$ and $p$ records the fraction of calibration rows where each reading actually exists. Noise in neighboring differences is correlated. Unavailable history is exactly zero.

For any linear response matrix B, the additional expected squared training loss per row is $\sigma^2\operatorname{tr}(B^\top QB)$. Add $N\sigma^2Q$ to the unnormalized ridge matrix before solving. The targets and the previous penalty toward a harmonic prior stay unchanged. The expectation is exact for the linear fit under these assumptions. It does not extend through displacement clipping, length correction or a camera stopping rule. [Noise regularization](https://doi.org/10.1162/neco.1995.7.1.108) and [learning with marginalized corruptions](https://proceedings.mlr.press/v28/vandermaaten13.html) precede this application.

| Assumed noise per axis | Error on noisy readings after fitting | Motion error after fitting | Error on original readings after fitting |
|---|---:|---:|---:|
| 1 mm | 4.54 | 4.23 | 4.20 |
| 3 mm | 6.07 | 5.82 | 5.32 |
| 10 mm | 9.32 | 8.55 | 8.01 |

At 3 and 10 mm the adjustment improved average position and 100 ms motion in every specimen. At 1 mm the mean position error slightly increased despite six wins. Even an accurate assumed variance cannot restore the original signal. The new option in [the instrument guide](../../../docs/cycle.md) is off by default. Calibrate on separate measurements. No extra noise model was tested prospectively.

## Reproduction

With the complete original [sweep](../../sweep) in `work/sweep`, use

```sh
python3 -m scripts.scan_stress --jobs 3
python3 -m scripts.check_channel
python3 -m unittest discover -s tests -p test_readout.py -v
```

The [implementation](../../../scripts/scan_stress.py) seeds each motion with `[31519, specimen index, clip index]` in roster order `TEST + DEV`. It reuses the same nominal predictions and seed across matched levels. One draw per motion does not characterize the full noise distribution. Before reporting results the recomputed uncorrupted estimates had to match the original stored trajectory within one micrometre. See the [case scores](sequences.csv), [per-specimen results](objects.csv), [means](means.csv) and [process times](analysis.json). Fitting the mechanical bases took 16.18 CPU seconds, additional filters and a consistency check took 0.61 seconds, and replay and grading took 41.10 seconds.
