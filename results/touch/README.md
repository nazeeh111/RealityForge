# Can an earlier intervention teach the planner where to look?

**The main test failed.** On 24 new simulated cables, asking one yes-or-no question cut the extra cost of choosing a move from 1.300 to 0.930 mm against the best policy without a reading. The 0.370 mm gain fell short of the required 1 mm. Two simulated grips also missed the acceleration limit. The best rule with a reading asked the same question for every goal. Giving the planner the goal in advance did not help.

The [frozen protocol](../../docs/touch.md) and [source revision](https://github.com/nazeeh111/RealityForge/commit/9eb83af6bb5cc28d57547a1de6d7ee8798e19a19) preceded all test simulation. The 12 simulation specimens from the [first support study](../fixture) now supply a library of discrepancies between measured **simulator** responses and mechanical predictions. The new cables have different dimensions and material parameters. Six new actions differ in direction or travel from the six old ones, with the same time profile. The diagnostic movements are reused. All candidates and responses for both answers were saved before either reference engine ran.

Each of the two numerical settings covers 864 runs. A test interaction is a complete 1.6 s trajectory after a fresh reset. The three primary conditions are free space, plane and sphere. A fourth, a rail, was absent from the training library. Those conditions, the 18 goals and all decisions share the same 24 independent simulated specimens. No robot, physical cable or human trial was involved.

## Which action would be worth taking?

The score charges the final 20 samples’ mean distance plus 30 mm times the fraction of those intervals with a support event. Each event means that total positive normal force exceeded 5 mN in some integration step. Regret subtracts the cost of the best simulated move for that goal. Even with perfect choice, the six moves cost **59.563 mm** on average including the penalty. A low regret can coexist with a large absolute miss.

| Rule | Regret (mm) | Actual distance (mm) | Contact fraction | Two different moves |
|---|---:|---:|---:|---:|
| Mechanics, no reading | 1.327 | 52.959 | .264 | 0% |
| Best no reading, half correction | 1.300 | 53.930 | .231 | 0% |
| Full correction, no reading | 1.312 | 53.826 | .235 | 0% |
| Full correction, motion question | 0.918 | 52.849 | .254 | 10.4% |
| Full correction, question tailored to goal | 0.930 | 53.275 | .241 | 60.2% |
| Full correction, question shared across goals | **0.746** | 53.316 | .233 | 18.1% |

The last column counts policies that choose different moves for yes and no. The noise is averaged analytically. No fee is charged for testing or resetting. The goal-specific rule improved on the best no-reading method for 17 of 24 cables. Reselecting the rival in 20,000 whole-specimen resamples gave a 95% interval of **[0.0025, 0.5306] mm**. Six rivals were selected at least once. Against the strongest other one-bit rule, the gain was **−0.183 mm** with interval [−0.442, −0.040]. The paired comparison to the shared question alone had interval [−0.400, 0.012]. The first comparison chooses among all one-bit rivals again on each draw. The second fixes one rival.

With no contact penalty, the prespecified policy saved 0.396 mm over the best no-reading rival. On the rail **with** the penalty, the direction reversed. Regret rose from 5.145 to 5.900 mm. The earlier drive convention also reversed the primary result, from 5.838 to 6.501 mm.

## What about the trajectories?

The motion question optimizes expected reduction of squared positional uncertainty. It differs from the goal-specific question. Distances below are in mm. Change uses a 100 ms displacement. Brier is squared error in the probability of a contact event.

| Motion forecast | Position | Change | Edge | Late | Brier |
|---|---:|---:|---:|---:|---:|
| Best no reading, corrected free space | 8.655 | 4.404 | 4.115 | 14.181 | .277 |
| Corrected menu, no reading | 9.131 | 4.304 | 4.323 | 15.231 | .128 |
| Earlier drive library, one bit | 11.269 | 4.735 | 4.709 | 16.405 | .108 |
| Empirical transport, one bit | 9.595 | 4.614 | 4.207 | 12.838 | .075 |
| Corrected free space, one bit | 8.346 | 4.247 | 3.985 | 13.954 | .277 |
| Bare mechanics, one bit | 7.771 | 4.263 | 3.556 | 11.871 | .085 |
| Shared adjustment, one bit | 6.438 | 4.020 | 3.091 | 9.716 | .074 |
| Corrected menu, one bit | **6.168** | 4.016 | 2.943 | 9.228 | .073 |

Against the best no-reading estimate, the corrected motion question saved 2.487 mm [2.112, 2.857], improving all 24. Compared to the best fixed support with a reading, the gain was 2.178 mm [1.615, 2.741] on 22 of 24. Against the strongest other one-bit estimate it saved only 0.270 mm [0.073, 0.486]. **The acceleration failures invalidate every primary pass**, including these motion comparisons.

With the motion bit the full correction averaged 27.32 hits, 2.64 false alarms and 16.78 misses per 159 intervals. Archived contact events disagreed with nominal geometry on 12.0% of candidate intervals. The conditional means need not obey equilibrium. On the rail the corrected menu lost to a fixed free-space forecast with one bit on all 24 specimens, 10.804 versus 8.988 mm.

## A problem with the instrument

Changing the grip implementation alone, including interpolation, moved free points by **16.342 mm** on average and changed 9.27% of event labels under the primary conditions. The older training library was worse by 5.102 mm for motion under the new drive. In the older drive simulation, that older library was better by 3.947 mm. Similar sampled grip positions do not establish comparable conditions.

The distal grip stayed within 4.218 mm of its command. The proximal acceleration discrepancy exceeded 0.01 m/s² on plane trials 009 and 012, reaching 0.01075 and 0.01138 m/s². The largest interval peak was 271.703 N on trial 009. This simulated reaction is not a plausible load estimate for a real fixture without separate validation. These cases remain in every applicable mean.

## Audit and cost

Use `python3 -m scripts.check_touch` to reconstruct every gate from the summaries. [Regret](plans.csv) · [Motion and events](motion.csv) · [Earlier regret](earlier_plans.csv) · [Earlier motion](earlier_motion.csv) · [Geometry mismatch](prior.csv) · [Grip checks](quality.csv) · [Decision intervals and selections](verdict.json) · [Checksums](receipt.json) · [Timing](timing.csv).

Recorded process and child CPU seconds include 80.59 for the earlier calibration bank, 87.93 for matched calibration, 0.17 for input preparation, 6.52 for prior construction, 23.93 for all ten prediction methods together, 233.17 and 200.92 for the two reference settings, and 55.55 for scoring and reissuing predictions. Timings exclude installation, builds and final writes. Summed wall times include worker overlap and contention. See the [reproduction instructions](../../docs/touch.md#reproduction).

[Replaying the two failed plane contacts](../exploratory/grip) with eight times as many integration steps left the extreme reactions in place. Increasing numerical inertia made the acceleration discrepancy small without removing the high forces. The original result and criteria are unchanged.
