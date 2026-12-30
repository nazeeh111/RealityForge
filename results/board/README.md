# Which assumptions improved a four-lead forecast?

**Estimating how the fixtures rotated was more valuable here than changing friction laws.** With the tracked starts and current grip positions, the main archive-corrected rod reached **13.665 mm** mean position error using turns inferred through the preceding camera frame. The best of 41 position-only alternatives reached **18.181 mm**. That comparison passed. The broader claim against the strongest of all 71 primary rivals failed.

The [identity split](../../docs/board-split.md) preceded the [method and threshold freeze](https://github.com/nazeeh111/RealityForge/commit/05265c7504cb529ce161e07511b1290ffdd1c271). The [protocol](../../docs/board.md) explains the physical model, information available at each step, failure penalties and gates. There were eight calibration takes, three development takes, then 25 retained recordings with 3,958 scored ticks. Each input starts at its own sample 0. Score the complete remaining motion from sample 2. The [video-only test](../video) uses the **same recordings**.

Each recording gets one vote. These are repeated measurements of a single apparatus on three filename dates. The date groups contain 16, 3 and 6 recordings. There is no independent-object interval to estimate. Fixture motion is supplied up to each prediction. Image patches can include parts of wires. The source tracker could have smoothed across time. This establishes conditional estimation under a known action history.

## Two tracked poses at the start

The table uses all 56 interior nodes. The column headed “Change” scores errors in one-second displacement. “Edge” compares edge vectors, including orientation. “Late” scores the final quarter of each suffix. Lower is better throughout. All values are mm.

| Estimator | Position | Change | Edge | Late |
|---|---:|---:|---:|---:|
| Released PyTorch spring forward model, fitted grid | 29.330 | 4.066 | 9.175 | 42.450 |
| Temporal network, positions only | 32.523 | 5.281 | 18.291 | 39.502 |
| Temporal network, delayed turns | 28.166 | 5.699 | 16.390 | 33.902 |
| Best position-only rival | 18.181 | 3.177 | 5.771 | 24.827 |
| Base rod with delayed turns | 17.998 | 3.414 | 6.266 | 23.698 |
| Best primary rival, mixture within viscous family | 13.937 | 3.553 | 5.205 | 18.796 |
| Main rod with archive correction and delayed turns | 13.665 | 2.975 | 4.809 | 18.913 |
| Separate control, archive correction within sliding family | 11.322 | 2.870 | 4.184 | 16.795 |
| Separate control, archive correction and switching | 11.619 | 2.913 | 4.271 | 16.832 |

[All means](means.csv) · [Every recording](takes.csv) · [Decision checks](decision.json) · [Costs](costs.csv)

- Relative to the base rod, the correction improved 25 of 25 takes. Against the best primary rival it improved 21, but the 0.272 mm mean saving fell short of both 1 mm and 10%. On the nine later takes the main method lost by 2.023 mm. The gain from added camera evidence also reversed on the three middle-date takes.
- The best mean above came from a prespecified control outside the main comparison. Its ranking is retrospective. Comparing per-lead law choice to one fixed family gave 15.216 versus 15.059 mm. Online switching gave 14.543 versus 13.937 mm. The corrected switch changed laws on every recording and lost to the corrected single-family control in 17 of 25. These trials give no reason to interpret a switch as discovery of a physical regime.
- The C++ and third-party PyTorch spring implementations use the same initial data and fitted settings. The PyTorch run uses the released forward module adapted to this board. Neither implements a full image-based twin training pipeline. The [release audit](../../docs/audit.md) explains which comparisons were possible.

## What failed downstream?

At each sample the plan inspected the pair with smallest predicted gap. Its mean excess gap over the actual closest pair was **3.885 mm** versus **3.093 mm** for the best rival. A second task aimed a 20 mm radius view at point 8 of each lead. The main miss rate of 18.1% versus 22.7% missed the five percentage point threshold. Neither task involved physical actuation.

Among 1,009 projected crossings in the six pairs, the main method found 744, missed 265 and produced 544 false crossings. At a 10 mm proximity threshold it found 972 out of 1,271 with 634 false positives. These are segment distances in projection. No depth, force or confirmed contact labels were available. At the original 4 Hz some events can be missed between samples.

## Can one image replace the initial shapes?

With tracked endpoints, joint selection among proposed routes improved the opening estimate to **10.766 mm** from **19.471 mm** for the fitted template bank. That comparison passed with 17 strict wins. The separate overlap penalty improved only five recordings against independent selection. Motion improved from 36.581 to 23.618 mm against the bank, with 14 wins where 16 were required.

Compared to using the two tracked poses, the reconstructed start cost 9.953 mm on average, 39.373 mm at the 90th percentile and 63.138 mm in the worst recording. The [replacement criteria](initialization.json) failed. An extra uncertainty-selected XY measurement at the start gave 9.594 mm outside both candidate query locations versus 10.249 mm using the fixed point. Motion won on only seven takes. The retained alternatives can all be wrong.

## Can one narrow line of pixels per step help?

On 36 other nodes, cycling a delayed measurement improved **14.613 to 13.471 mm** with tracked starts. The best fixed arrangement reached **14.235 mm**. The best burst control reached 13.442 mm. With the image start, cycling improved 24.983 to 23.859 mm. Both conditions missed the 10% threshold. The greedy schedule returned 1,862 readings in 3,933 attempts with tracked starts, compared with 3,425 for cycling.

The tracked-start cycle produced 38 returns with no same-wire intersection and 78 with another wire closer to the reported offset. These categories can overlap. The scan ran within eight pixels of 249 of 141,588 nominally unqueried landmark times. The detector and tracker share image evidence. Independent evaluation also needs separate instrumentation.

**Appearance is separate.** Fraction of dark ridge samples rose from 0.548 to 0.642 for tracked-start cycling. The tracker itself scored 0.733. A darker line can represent the wrong wire. See the [appearance rows](appearance.csv), [measurement audit](readings.csv), [scan decisions](scan_decision.json) and full results for [tracked](scan_camera.csv) and [image](scan_reconstruction.csv) starts.

## Verification and compute

Use `python3 -m scripts.check_tables` to audit the public numbers, or follow [reproduction instructions](../../docs/board.md#reproduce) for the original data. The released [receipt](receipt.json) contains hashes, selected grid indices and training counts. All 2,475 main method–recording cells were present with no charged solver failures. The [diagnostics](diagnostics.csv) retain tracker discontinuities, low-contrast measurements, choices and route ambiguity.

On an arm64 Mac, the phase logs total 655.31 process CPU seconds and 242.70 child seconds. These include the fitting and training grid, the two neural fits, the third-party forward model, decoding, pose search, sensor trials, prefix checks and scoring. The direct spring rollouts alone used 231.37 process seconds. The 25 image reconstructions used 11.84 and their motion forecasts 10.02. Sum of logged wall times was 29,376.73 seconds on a heavily shared host. Phases overlap. These sums do not measure single-user latency. A host interruption required resuming from completed outputs. We checked surviving payloads against their earlier digests and recomputed incomplete stages before scoring. Incomplete attempts and setup outside the timers are absent from those totals.
