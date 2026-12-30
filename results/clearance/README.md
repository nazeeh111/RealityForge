# Knowing when one measurement matters

**Only 28 of 432 cable–goal pairs offered any net benefit from a binary test** under the retrospective calculation. The model requested 22 tests. Fourteen of those requests coincided with the 28 opportunities. Its worst expected extra cost was **0.666 mm**, compared with **0.548 mm** for the best of 27 no-reading planners. The primary decision test failed.

A different question had a positive result. With one reading, retaining several support types reduced motion error from **6.962 to 5.367 mm** against the best single-support model on the three familiar support types, improving every specimen. That comparison passed its secondary criteria. The best other one-bit method reached **4.714 mm**. On the rail outside the menu, the ordering reversed. These are simulations.

## How much could any test have helped?

The [protocol and code](https://github.com/nazeeh111/RealityForge/commit/00664391a7dd97032abb3f5b08daab3774770b9d) were frozen before 24 new specimens were generated. We trained on ten earlier simulated cables and changed the six possible action programs. Each decision concerns one free point and a target in 3D. The planner must choose the diagnostic and **both** possible moves before seeing the response. It can also decline the measurement. Read the [information and custody rules](../../docs/clearance.md).

The primary score subtracts the cost of the best move for the actual support. Cost is the average final 3D miss plus a 30 mm penalty times the fraction of the last 20 intervals with a support reaction, plus 0.25 mm for ordering a test. The one-bit sensor uses a threshold on the vertical displacement of point 6. Integrate over uniform noise of ±6 mm, take the worst support and a zero error of up to ±2 mm for each specimen and goal, then average. Only 24 specimens are independent.

For a diagnostic ceiling, give a planner the true outcomes of all six alternatives under all three possible supports for that cable. Hide only which support is active. This is impossible in normal use. We independently check the value of the best random choice without a reading using the two bounding distributions in [each payoff matrix](oracle.csv).

| Retrospective control | Mean worst expected extra cost (mm) |
|---|---:|
| Best fixed move for each cable and goal | 0.526 |
| Best random mixture without a reading | 0.324 |
| Optimal fixed or binary policy before any fee | 0.000095 |
| Can skip to the free mixture, with fee | 0.016 |

A common optimal move existed for 404 of 432 requests. The remaining 28 had a mean potential saving of **4.754 mm** each. Across all requests even this oracle could save only 0.308 mm over the oracle lottery. With the strongest actual no-reading competitor at 0.548 mm, a full 1 mm gain in nonnegative regret was also impossible. The registered margin remains unchanged.

The [retrospective request audit](requests.csv) finds that the 14 correctly targeted tests covered **34.5%** of the total *possible* saving. This measures where the planner looked. It does not establish that it used the answer correctly. Dropping the free-lottery check left every one of the primary rule's 432 decisions unchanged. The control still matters mathematically, as the [identical-sensor example](../../docs/instrument.md#why-the-free-lottery-matters) demonstrates.

## Did any method improve the decision?

| Forecast and rule | Worst (mm) | Average (mm) | Distance (mm) | Tests |
|---|---:|---:|---:|---:|
| Shared correction, free mixture | 0.548 | 0.238 | 44.284 | 0 |
| Corrected, single fixed move | 0.582 | 0.255 | 44.349 | 0 |
| Corrected, free mixture | 0.656 | 0.315 | 44.376 | 0 |
| Corrected, protected reading | 0.666 | 0.230 | 44.476 | 22 |
| Corrected, common priced question | 0.703 | 0.236 | 44.456 | 22 |
| Half correction, shared question | **0.477** | 0.165 | 44.223 | 11 |

Average uses equal supports and zero offset. Distance omits the penalty and fee. Even the best realized move with the support known costs 50.987 mm on average once reaction intervals count. The primary gain was **−0.118 mm** with 9 wins and a paired 95% interval of [−0.368, 0.061] after reselecting the rival. The best other binary rule was the half correction with a common question. The 0.071 mm difference between its worst score and the best no-reading score is a retrospective ranking. The common and fee-aware common designs had the same aggregate performance for the full correction.

## Which part helped motion?

These forecasts use a different question, chosen to reduce uncertainty about all six new motions. Give each eligible method one reading at zero offset. Errors average over the ten free points and the complete 159-sample suffix. Edge compares the nine interior edge vectors. Change uses a 100 ms lag. Late covers the last 40 samples. Brier is the squared error in event probability.

| Method | Position | Edge | Change | Late | Brier |
|---|---:|---:|---:|---:|---:|
| Full correction without reading | 6.326 | 3.090 | 4.122 | 9.633 | .095 |
| Shape-weighted without reading | 5.755 | 2.872 | 3.741 | 8.972 | .095 |
| Empirical with one bit | 8.110 | 3.449 | 4.648 | 9.992 | .050 |
| Mechanics with one bit | 6.405 | 2.800 | 4.192 | 9.119 | .047 |
| Best fixed support with one bit | 6.962 | 3.285 | 4.751 | 10.470 | .137 |
| Shared adjustment with one bit | 5.440 | 2.486 | 3.983 | 7.828 | .049 |
| Full correction with one bit | 5.367 | 2.455 | 3.990 | 7.783 | .048 |
| Shape-weighted with one bit | **4.714** | **2.201** | **3.573** | **6.942** |  .047 |

The corrected model's 1.595 mm advantage over the strongest fixed-support one-bit control had a paired interval of [1.260, 1.970] mm and 24 wins. Its gain over the strongest no-reading forecast was only 0.389 mm [0.042, 0.729]. Against the shape-weighted one-bit method it lost 0.653 mm [0.431, 0.894]. Each interval uses 20,000 paired specimen resamples. There is no adjustment for multiple comparisons. The shape-weighted method was prespecified as a rival. Its first-place ranking is retrospective.

Shape weighting used the distance between starting curves to weight otherwise identical paired histories. It averaged 163.25 expected hits, 48.92 false alarms and 27.52 misses per six motions. The full correction had 149.70 hits, 35.71 false alarms and 41.07 misses. The small position difference between shared and separate adjustments also limits any claim that the mechanical structure must change.

**The omitted rail matters.** All 24 corrected forecasts lost to the free-space one-bit alternative, 8.404 versus 5.584 mm. Shape weighting still gave 7.706 mm. Worst decision cost increased from 2.200 mm without a test to 3.201 mm with the proposed rule. A free-space position forecast can have low average error yet fail to detect any rail reaction.

## Quality and cost

There were 270 library and 864 test trajectories. The least screened end-link clearance was 15.186 mm. The maximum recorded test values were 0.756 mm distal travel error, 0.000179 m/s² acceleration discrepancy, 0.697 mm sampled penetration bound and 2.392 N simulated normal force, rounding up. Every numerical guard passed. Reduced penetration after changing both grips and the specimen cohort does not isolate the cause of the [earlier failures](../touch).

Process CPU seconds for input preparation, fitting, all forecast variants and reissuing with scoring were 0.195, 5.679, 21.547 and 32.435. Calibration simulation added 2.924 process and 61.873 child seconds. Test simulation added 7.794 and 194.128. Timing excludes compilation, installation and final report writes. The shared-host wall times overlap.

[All actions](decisions.csv) · [Motion](motion.csv) · [Instrument checks](quality.csv) · [Timing](timing.csv) · [Conditions and intervals](gates.json) · [Commitments](receipt.json)

Run `python3 -m scripts.check_clearance` and `python3 -m scripts.probe_opportunity` to audit the released summaries. To regenerate the last join after repeating the [study](../../docs/clearance.md#reproduction), run `python3 -m scripts.probe_opportunity --root work/clearance/study --report work/clearance/study/results` once. It requires the complete original commitment and will not overwrite a previous report.
