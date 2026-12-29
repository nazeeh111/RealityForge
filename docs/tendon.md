# Conditional prediction of force and moment on the bench

## Question and units

Does calibrating a response profile with shared gains across the six channels of a force sensor help predict heavier-load runs? Separately, can selecting an effective law improve on fitting a fixed law? Does choosing when to sample help? The tests concern the **measured six-axis signal**, including possible tare, transmission, friction and mounting effects. No local contact, actuator torque, tendon tension, true joint angle or force at a specific cable point is identified.

Use the [initial split](tendon-split.md) and [pinned numerical inventory](../experiments/tendon/source.py). The bench uses one flexible joint. Two 0 g and two 5 g recordings train every method. Both authors' higher-load folders are held out here. Score all four trials at 10 g and all four at 15 g. The nominal mass, clock, duration and current theoretical angle in degrees are known. The authors document 5,000 samples per run at 50 Hz. The outcomes are three force components in newtons and three moment components in newton-metres. Nothing infers the withheld pose from them. All sensor frames, actual loads, channel identities and timestamps are taken as supplied. The available sources cannot independently verify alignment or bias.

Only the training split has been used for development. The original input waveform repeats up to phase there. A prior that can identify that program from two initial angles is an essential control. Distinguish within-program load transfer from any new waveform. After sealing, check the maximum mismatch to the first training command under the two-angle alignment. Separately minimize maximum mismatch over all circular shifts using the full angle sequences for audit only. A value below 0.00001 degrees is treated as an exact repetition to practical precision. Also report greater discrepancies without dropping any trials. Verify assignment to each named source and check every contiguous 50-sample window of the six measured channels for exact duplication across trials. Any source, roster, response duplication or digest inconsistency invalidates a pass.

Use the second alignment to compare every pair of raw trials after centering each channel independently. Flag a possible copied trace if the RMS vector difference is below 1 mN for force or 0.02 mN m for moment, or if the three correlations of first differences for either quantity all exceed 0.995. Any flag prevents a pass. Retain all scores in the event of a duplicate flag. This screening cannot establish independent acquisition.

## Access to observations

- **Start** uses two sensor readings at indices 0 and 1. Predict every subsequent sample through index 4999, including all reversals. For comparison with longer adaptation, also score the same estimate over 1000–4999.
- **Uniform** is the primary information budget. Take 16 full sensor observations in the first 20 seconds. The indices are 0 and 15 evenly spaced integers from 1 to 999 with nearest rounding. The first 1,000 samples are reserved for calibration and the remaining 4,000 consecutive samples are all scored.
- **First**, **random**, **grid** and **active** use 16 observations each and the same suffix. Use the first 16, a fixed random sample of 14 plus the first two, another fixed sample of 14 on the active grid plus the first two, or the schedule below. The **dense** sensitivity analysis uses all first 1,000 readings. Every estimate is frozen against further force feedback. Heavy-load recordings cannot inform any other trial.

The custodian writes each permitted observation stream separately from the nominal angle sequence. A streaming realization receives one angle at a time, retains 401 input values and five internal deformation states, and computes current causal features. No centered time differences or test smoothing are permitted. A separate matrix operation acts along the feature dimension only. Phase lookups use the first two command angles and previous training periods. Adaptation sees reference predictions at the requested indices and the permitted six-axis readings only. Save start-only predictions before reading longer packets. Recompute start and uniform predictions on each run with truncated commands at lengths 71 and 1,411, respectively, using an independent vectorized realization. Require agreement within absolute 1e-9 and relative 1e-11.

## Response library

Each method uses four numeric profiles of shape 5,000 by 6. The **phase** profiles are previous training traces, smoothed by a circular Gaussian of width three ticks truncated at twelve ticks. Independently choose each training start minimizing squared error of the first two nominal angles and then read cyclically. A mismatch later does not change the phase estimate.

Other profiles use memory models or nonlinear regression. Fit one model on each training run. For each channel choose a ridge penalty from 0.000001, 0.0001, 0.01 and 0.1 by mean absolute error on the last 30% after fitting on the first 70%. Standardize features on the fitting data, use mean square loss plus the penalty on squared coefficient norm and leave the intercept unpenalized. Refit on the complete training period. The smoothing used for phase replay is absent here.

Write s for angle divided by 45 degrees, v for 100 times the backward difference with the first value repeated, and r for a slip threshold. Each stop accumulates the change in s and clips this internal displacement to [−r, r]. Initialize at zero, use displacement divided by r as a feature. This represents an elastic element with a sliding limit. Fitted readout coefficients can take either sign. The combined model has no passivity or force-balance guarantee.

| Reference model | Features or selection |
|---|---|
| Static | s, absolute s, square, signed square, sine of the angle and one minus cosine |
| Fixed | Static, velocity, absolute velocity, saturated velocity, s times velocity, one stop. Tune r separately in each channel across 0.02, 0.07, 0.2, 0.45 and 0.85 |
| Slip | The same terms with five stops simultaneously, plus s times each stop |
| Slack | Static and velocity terms, the 0.2 stop with its absolute value and product with s, and ten positive-part functions for both directions and thresholds 0.15 to 0.9 |
| Choose | Select one of the four preceding laws per training run and channel by validation error |
| Bank | Keep the union of the above terms, plus every absolute stop displacement |
| Delay | s, v and delayed s at lags 4, 12, 25, 50, 100, 200, 400 with first-value padding. Add all quadratics, individual cubes and absolute values |
| Nonlinear | Same nine inputs plus 128 random tanh features with fixed Gaussian weights and biases, seed 12678 |

See the [numeric definitions](../forge/wrench.py) for every basis and threshold. History operators and nonlinear time series regression are established. This comparison tests a finite family of input and transfer assumptions. The bank contains the terms selected by the changing model. Validation can change regularization without gaining expressive power.

## Calibration across loads

Let Z and M denote the mean unloaded and mean 5 g profiles. Let D be half the signed difference of the two 5 g profiles. The two unknown coefficients multiply half the difference M−Z and the contrast D, both scaled by nominal grams divided by five. Start at M. Normalize the residuals of each channel by the fixed scales [12, 12, 17] mN and [0.45, 0.50, 0.22] mN m, chosen from the training variability. Fit by minimizing summed squared standardized error plus squared coefficients. All six constant offsets are free. **Joint** adds both a common pair of coefficients and one pair per channel, with channel-specific design columns scaled down by 0.22. **Shared** drops the latter, and **separate** drops the common pair and gives the channel columns full scale. These are empirical response directions. They do not specify a load orientation.

For all nine profiles compare joint fitting and averaging the four profiles with fitted offsets. For phase replay also compare shared and separate fitting, using Z alone, using M alone, extrapolating the two means linearly in mass and using the single best training trace by standardized adaptation loss. Each estimates the channel offsets on the same observations. Include holding the last available reading. Add phase with joint adaptation but with the load multiplier fixed at one for both masses. The mass scaling in the joint adapter is equivalent to weakening regularization by the square of the multiplier. Offsets can absorb static gravity. The test cannot identify load direction or prove a physical model of mass. These 26 estimators have the same data budget. Report costs and all seven sensing schedules separately.

## Experimental timing

The active selection uses the phase profiles from the first two commands. Let G stack the normalized coefficient and free offset columns. Starting from observations 0 and 1, repeatedly add one of the times 19, 39, …, 999 without replacement. With P the inverse of the parameter penalty plus the Gram matrix of all selected rows, minimize the trace of the covariance of the remaining 4,000 predicted force vectors after adding a candidate block. Use the profile design of those times, projected into force units. All elements needed for scheduling are indexed from the training records. A matrix inversion identity computes the decrease for every candidate. Actual sensor values play no part in selection. Conditioning on the wrong waveform, load gain or independent-noise assumption can defeat this criterion. The [unit test](../tests/test_tendon.py) checks the greedy choice by explicit inversion.

## Metrics and decisions

Score each complete suffix by the time mean Euclidean force error in millinewtons. Compute moment error separately in millinewton-metres. Compare changes ten samples apart, the mean force error magnitude over the last 500 steps and the 95th percentile of force error magnitudes over the entire scored suffix. For offline review of this fixed program also compare the peak five-sample average of the force magnitudes. Report absolute peak error and the shortfall in measured magnitude at the earliest predicted maximum relative to the attainable recorded maximum. This last calculation is a retrospective timing diagnostic. It gives no actionable force limit.

Average all eight trials equally and report the four trials within each mass separately. They come from one apparatus. Report every paired difference and leave-one-trial-out means, reselecting the competitor. A population interval across independent objects is inapplicable.

1. **Primary.** Compare phase with joint adaptation under uniform sampling with the best of the other 25 estimators by overall mean force error.
2. **Selection.** Compare choose with joint adaptation under uniform sampling with the best of the other seven non-phase operators with the identical adapter.
3. **Timing.** Compare active timing for phase with joint adaptation with the best of first, random, grid and uniform timing for that same estimator.

The two random schedules use single draws. Limit timing conclusions to the named schedules. Break ties by schedule and method names. Each decision requires at least 5 mN and 10% gain, strict wins on six of eight trials, positive mean gain under both loads, no more than 0.1 mN m worse mean moment error and 2 mN worse change error in force, and no failures anywhere. These are engineering margins for this comparison only. No p-values, population inference or multiple-testing claims. A missing row or failed integrity check invalidates the run. A nonfinite prediction or a component above 100 in absolute recorded units incurs 100,000 on each metric. Retain failed trials.

## Reproduction

Use Python 3.11 or later with NumPy. Inspect the [source terms](audit.md) before downloading. Only numeric observations are read. Keep the fetched data and private sessions local. Cap numerical thread counts using the variables in the [reproduction guide](reproduce.md). The first stage reads the two test split files. The final audit also reads the combined source file after verifying the seal.

```sh
python3 -m unittest discover -s tests -p test_tendon.py -v
python3 -m scripts.tendon_check --out work/joint-practice
python3 -m experiments.tendon.run prepare
python3 -m experiments.tendon.run predict
python3 -m experiments.tendon.run score
```

The practice command adds simulated disturbances to the training recordings and exercises all stages. These results are solely engineering checks. The predictor is a separate process and the input interfaces are restricted by software. The same operator can access all local files. An independent trial must separate storage and custody.
