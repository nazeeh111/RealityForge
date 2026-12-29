# One extra reading per sample

Across **294 previously unscored motions on 11 familiar specimens**, sampling a different cable marker at each tick reduced the average position error at the other points from 7.35 to **3.83 mm**. The comparison gives the fixed marker hindsight. For each specimen it uses the site, history width and base predictor with the best measured position score. The cycle and each static predictor receive one 3D measurement per tick with a one-tick delay, in addition to the grip positions. Switching requires three to six installed locations and an addressable measurement system.

The [pre-outcome commit](https://github.com/nazeeh111/RealityForge/commit/e4894ef3c97bf9c9e6331708c1582af712068fa4) fixed the [method and decisions](../../docs/sweep.md). Predictions cover all 498 post-start steps of every motion. Every candidate site and every grip is excluded from all losses. The 11 specimens have equal weight. The 10,000 paired object resamples give a descriptive 95% interval for the 3.523 mm reduction of **2.635 to 4.431 mm**. All 11 object means improved. The burst control came within 0.028 mm of the cycle. These controls point to spatial coverage as the main benefit. The small difference from bursts favored cycling on ten specimens with a paired interval of 0.014 to 0.044 mm. No formal equivalence test was run. The experiment cannot distinguish actual hardware reliability or establish a general advantage of the order.

## What accounted for the improvement?

| Method | Position | 100 ms motion | Last 100 | Segment vectors | Online trigger regret |
|---|---:|---:|---:|---:|---:|
| Revised hybrid, grips only | 15.46 | 9.91 | 17.55 | 6.82 | 72.20 |
| Revised hybrid, static site chosen in calibration | 7.73 | 5.40 | 8.40 | 4.35 | 71.09 |
| Best static site, width and model per object in hindsight | 7.35 | 5.34 | 7.97 | 4.25 | 69.76 |
| Best static choice on each clip in hindsight | 6.94 | 5.24 | 7.70 | 4.05 | 70.42 |
| Learned delay model with cycling | 5.63 | 4.95 | 5.91 | 3.56 | 77.00 |
| Fixed preload hybrid with cycling | 3.98 | 3.44 | 4.18 | 2.80 | 69.81 |
| Revised, harmonic extension only | 5.57 | 4.69 | 6.14 | 3.41 | 70.67 |
| Revised, latest values only | 4.54 | 4.17 | 4.97 | 2.95 | 71.00 |
| Revised, zero gain prior | 4.26 | 3.30 | 4.51 | 2.87 | 71.27 |
| Revised, one shared matrix | 3.93 | 3.34 | 4.18 | 2.76 | 70.80 |
| Revised, burst every K ticks | 3.86 | 3.25 | 4.09 | 2.63 | 70.82 |
| Revised, cycle with 100 ms delay | 8.33 | 7.76 | 8.90 | 4.64 | 76.08 |
| **Revised, cycle with 10 ms delay** | **3.83** | **3.21** | **4.06** | **2.66** | **70.87** |

All values in mm. `K` is the number of sites. The burst reports all of them at the end of a block and can spend up to K times the peak bandwidth. Its 492–495 readings compare with 497 for a cycle. The tied matrix and wide static methods have the same number of independent coefficients and training rows. The five final geometric corrections account for a modest improvement from 4.00 to 3.83 mm. Static hindsight policies cannot be deployed prospectively.

**The primary schedule decision passed. The secondary representation decision failed.** With exactly the same measurements and filter, revision improved by 0.156 mm over fixed preload (3.92%, 5/11 wins, paired interval −0.130 to 0.474 mm). It did not meet the 2 mm and 10% criteria. Without the additional measurements, the revised hybrid was worse than preload (15.46 vs 15.25 mm). These results do not demonstrate a general advantage for revision or an improvement to open-loop forecasting.

On six branching specimens, the cycle's 100 ms motion error averaged 1.79 mm versus 4.80 mm for the same base with only the grips and 3.15 mm for its calibration-selected static estimator. The preceding [tracked comparison](../branches) used another source, another rate and another sensing layout. The new experiment cannot identify which of those differences matters across studies. **The camera comparison depends on the reference.** Against the static position oracle the cycle increased trigger regret by 1.11 mm. Among static sites chosen using calibration data, the revised hybrid gave 71.09 mm and the preload hybrid 69.63 mm. The cycle’s 70.87 mm falls between them. A better shape estimate need not improve the first crossing of a threshold.

## Controls on scope

- The 237 motions from unused training folders gave 3.15 mm with the cycle versus 6.10 mm for the static oracle. The other 57 from evaluation folders gave 5.01 versus 9.55 mm. These are additional actions on already studied objects. No commissioning on unfamiliar hardware or new material lots was performed.
- All 23,940 forecast scores were available. No exact 25-frame overlap was reported among additional targets or with the embargoed recordings. File numbers do not independently verify time separation. A single operator could access the local files. The pipeline imposes software interfaces and checks hashes. It has no independent custodian.
- The dense recording supplies the delayed samples. Marker identities, placement, initial poses and synchronized 100 Hz sampling are given. One fewer transmitted coordinate does not remove the physical marker or alter upstream tracking. The study does not compare latency, sensor count, total power, visibility, packet loss or contact force on physical devices.
- The [receipts](receipts.json) record process CPU and wall times. Preparation used 12.18 CPU s and shared reconstruction 0.39 s. Search, response simulations, hybrid learning, calibration forecasts and all observation fits totaled 21.54 s for revision and 21.17 s for preload. The revised primary rollout used 5.19 s for mechanics, 2.87 s for correction and 1.78 s for the cycle. The corresponding preload costs were 4.96, 2.79 and 1.78 s. All instrumented phases including alternatives totaled 204.70 s before 30.83 s for scoring. These timings exclude data acquisition and uninstrumented file operations. Summed worker wall times overlap.

## Verify locally

Run `python3 -m scripts.check_sweep` to check the input and forecast receipt digests, 11 specimen rosters, measurement budgets and [decisions](decision.json) independently of the original scorer. Inspect the [clip table](sequences.csv), [specimen table](objects.csv) and [aggregate results](means.csv). All terms for original data remain with their owners.

For a single real example on a fresh checkout, use `python3 -m scripts.one_scan`. This fetches the pinned DEFORM release, reconstructs DLO2, compiles a C++ receiver with no future command path, sends the four grip positions and addressed log, and compares with the registered recording. Open `work/one-scan/RealityForge-Cycle.html` locally. The example has 3.200 mm average error at five never-sampled points. Its 497 extra observations distinguish it from the [original grip-only demo](../../README.md#score-a-real-recording), which has eight scored points and a different motion.

To check packet timing, run `python3 -m scripts.stream_check work/one-scan/session.json`. The reader must supply each pose before the next input is sent. See the [instrument instructions](../../docs/cycle.md) and [prospective comparison protocol](../../docs/validation.md) before using independent hardware.
