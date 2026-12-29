# Forecasts of force and moment under heavier loads

Three comparisons on this bench **missed their registered criteria**. All eight runs were evaluated without missing forecasts. This is an extrapolation from the unloaded and 5 g recordings to 10 and 15 g on one cable-driven joint. It is a test of the six recorded sensor channels. It cannot validate a joint shape, a contact model or a medical device.

All twelve nominal angle programs matched a circular shift of the first to within 1.1 × 10⁻⁸ degrees. A model can recognize the phase using just two angles. This makes a strong control possible but **rules out a claim of generalization to a new waveform**. The [receipt](receipts.json) reports the worst discrepancy at the operational match and the best circular shift using the entire command for audit only. All load labels matched named source arrays. None of the 66 trial pairs triggered a near-copy flag. The smallest centered RMS differences were 29.07 mN and 0.564 mN·m.

Use the [interactive sensor bench](../../docs/bench.md) to inspect calibration readings, fit alternatives and try a different nominal drive. No recording is embedded in the public example.

## Holding the schedule fixed

Each method saw the same 16 sensor readings spread across the first 20 seconds, then no further sensor feedback for 4,000 consecutive steps. Errors average the norm of the three component errors at each step. Each run gets equal weight. Moment uses millinewton-metres. The change column concerns force increments over 200 ms.

| Predictor | Force, mN | Moment, mN·m | Change, mN |
|---|---:|---:|---:|
| Hold the last observation | 173.01 | 5.09 | 28.16 |
| Angle and static response | 56.80 | 1.12 | 25.36 |
| One sliding element, tuned threshold | 34.87 | 1.18 | 24.63 |
| Five sliding elements | 31.24 | 1.22 | 23.45 |
| Choose among four laws | 31.57 | 1.22 | 23.50 |
| All terms available, fixed bank | **30.28** | 1.14 | **23.24** |
| Polynomial delay model | 36.86 | 1.30 | 24.78 |
| Nonlinear lag features | 32.45 | 1.18 | 24.01 |
| Aligned profiles, linear in added mass | 98.19 | 2.68 | 27.91 |
| Aligned profiles, nearest trace | 60.35 | 1.39 | 23.29 |
| Aligned profiles, one common pair of gains | 32.17 | 1.07 | 24.62 |
| Aligned profiles, joint fit ignoring mass | 28.10 | 1.06 | 24.13 |
| Aligned profiles, common and local gains | 26.80 | 1.13 | 23.80 |
| Aligned profiles, separate gains per channel | **26.79** | 1.21 | 23.74 |

Both leading phase fits use offsets and two response directions derived from the previous load profiles. Partial sharing cost 0.007 mN on average and won four trials. It did slightly better on moment. The load multiplier effectively changes a regularization strength. Its difference from the mass-blind fit cannot identify the physical effect of a gravitational force. The fixed bank contains all terms available to the selector. Choosing the law by validation lost 1.29 mN and won three trials.

## Changing when the joint is measured

| Calibration for the joint phase fit | Samples | Force, mN on seconds 20–100 |
|---|---:|---:|
| Initial pair | 2 | 131.12 |
| First sixteen | 16 | 136.50 |
| Fixed random times | 16 | 29.64 |
| Fixed random times on the design grid | 16 | 28.48 |
| Greedy model-based design | 16 | 29.35 |
| Uniform | 16 | **26.80** |
| Entire first 20 seconds | 1,000 | 27.70 |

Against uniform timing, the proposed greedy schedule won once and cost 2.55 mN. The same number of readings spread uniformly performed better than the first sixteen on every trial. This last contrast is descriptive. The 1,000 observations are highly correlated and the design criterion assumes independent, correctly scaled errors and a valid response family. Collecting more readings cannot repair arbitrary model mismatch. The two-reading version also ran the entire 4,998-step suffix with 131.38 mN·mean force error.

## Reproduction and costs

The [original lock](https://github.com/nazeeh111/RealityForge/commit/9040c6e50f02f0e63228724e91002c8c016caea0) preceded the two higher-load downloads. The [reader correction](https://github.com/nazeeh111/RealityForge/commit/ed7aa5cf039a5bd85d6c1a3ddf3efcece816e549) handled whitespace in one variable name before any test forecasts. All 33 files from the interrupted preparation were byte-identical on retry. See the [review and correction record](../../docs/tendon-review.md).

Preparation used 0.44 CPU seconds. Fitting took 0.31 s, profile generation 1.25 s, scheduling 0.08 s, adaptation and prediction 0.39 s, prefix tests 0.29 s and scoring 3.62 s. These instrumented measurements omit time waiting for files or network requests and some I/O. All predictions were committed locally before the cross-check with the full dataset. A single operator retained data access.

Run `python3 -m scripts.check_force` to verify method locks, assignment, measurement counts, receipt hashes, all 1,664 [score rows](trials.csv), [means](means.csv) and [decisions](decision.json). There are 1,456 forecasts and 208 additional tail scores on the two-reading estimates. The [protocol](../../docs/tendon.md) gives raw reproduction instructions and explains the seven schedules. The [authors' release](https://github.com/Li71226006/CD-CJME/tree/716bffceb7f72e6443b9b495a46845885bea9c7b) supplies only the input channels for their original task. No original data, model coefficients or fitted traces are redistributed.

## Why can a better design criterion lose?

A [post hoc diagnostic](../exploratory/force-limits.json) separates two sources of squared force error. For each channel project the entire **observed suffix** onto an intercept and the two allowed directions of profile change. This deliberately infeasible calculation finds the lowest squared error possible for that profile family, even with perfect knowledge of the answers. The joint and separate fits span the same output space because both allow two channel-specific gains and an offset. They regularize that space differently.

If `y` is the measured signal, `o` its least-squares projection and `p` a prediction in that space, then the following identity holds by orthogonality.

$$
\|y-p\|_2^2=\|y-o\|_2^2+\|o-p\|_2^2 .
$$

The columns below are vector RMS values pooled over eight runs in mN. Their **squares** add. They differ from the registered average of vector lengths. The last column measures sensitivity to parameter changes. It is the square root of the time mean of the sum of squared single-coordinate half-widths for a one-unit increase in regularized calibration loss. It need not cover reality.

| Method | RMS error | Best suffix fit | Excess | Sensitivity |
|---|---:|---:|---:|---:|
| Phase, first sixteen | 176.78 | 26.18 | 174.83 | 67.51 |
| Phase, uniform | 30.19 | 26.18 | 15.03 | 9.83 |
| Phase, active | 33.28 | 26.18 | 20.55 | 8.90 |
| Phase, dense | 31.44 | 26.18 | 17.40 | 1.58 |
| Fixed bank, uniform | 34.90 | 27.62 | 21.35 | 9.31 |
| Selected laws, uniform | 37.04 | 29.17 | 22.83 | 9.18 |

The active design narrowed the stated sensitivity while increasing actual error. In the uniform phase fit, 75.2% of squared error lies outside the response span. This includes sensor variability and all omitted effects. It cannot be uniquely attributed to mechanisms. The fixed bank reduced both the best-fit and excess terms relative to the selected laws.

The [analysis code](../../scripts/force_limits.py) also computes how far the two initial commands are from a decision boundary between phases. Across the eight tests the smallest such Euclidean distance was 0.000669 degrees. A nearby alternative index does not necessarily imply a large prediction change. The phase method is tailored to this repeated command.

Run `python3 -m scripts.force_limits --out work/load-check.json` after acquiring the study inputs. The diagnostic must reconstruct the original registered means for every comparison before using the measurements to compute the oracle. Running without arguments checks the published aggregate arithmetic. A local independent read with SciPy 1.18.1 confirmed every numeric entry of all four source files.
