# A missing contact shape versus material adaptation

**The prespecified motion test passed on simulated spheres.** On 24 new cables the revised procedure reduced mean position error from 6.266 to 3.953 mm relative to the best of nine controls without a sphere. All 24 improved. A fixed library with the extra shape available from the outset did about as well across the full experiment. We found a benefit of including the right contact family. We did not establish that a model must change its structure during operation.

The [protocol](../../docs/expansion.md) and [source revision](https://github.com/nazeeh111/RealityForge/commit/8f3ba1df1c41532e5cfb588a40ec4a0989117ae6) preceded generation. The choices of compression, point and support came from a [retrospective analysis](../exploratory/support) on earlier simulations. This tests new material and shape draws and six different intervention displacements in the same MuJoCo family, with known geometry class, analytic starts, fixed timing and exact resets. There are no real contact measurements.

## What changed

Every estimator could use the same history, two poses, imposed paths and at most six nominal simulation batches per specimen. For the primary rule, measure the changes of point 6 in Y and Z from frame 1 to frame 145 of **compression**. Allow 10 mm per change. If none of two rail placements and an empty scene fit, use the nearest of three nominal spheres at supplied lateral positions. The material alternative spends the same three extra solves on stiffer, lighter, thicker cables under each original support. Continuous interpolation fits mixtures of the resulting curves. The original family also includes learned transport and hybrid controls.

Verify all 24 sets of forecasts and the decision code before generating any responses. Test each cable in four different conditions. Average over 81 noise scenarios, six subsequent motions, 159 post-start frames and ten free points. Resample whole specimens, reselecting the strongest global rival in each of 20,000 draws. The primary gain was **2.313 mm** (36.9%, paired 95% interval 1.762–2.937 mm). Edge, 100 ms displacement, Brier and numerical checks passed. The smallest gain was 0.368 mm on specimen 019. All other comparisons below are descriptive.

| Sphere condition | Position mm | Edge mm | 100 ms mm | Final 40 frames mm | Brier | Outside 8 mm |
|---|---:|---:|---:|---:|---:|---:|
| Original three, no reading | 6.266 | 3.067 | 3.473 | 11.345 | .264 | 61.47% |
| Nearest of original three | 7.017 | 3.371 | 3.794 | 12.866 | .314 | 58.72% |
| Retune on rejection | 7.963 | 3.795 | 5.406 | 12.029 | .340 | 57.72% |
| Fit continuous response mixture | 9.053 | 4.175 | 5.550 | 14.175 | .328 | 61.96% |
| Archive transport | 11.312 | 4.888 | 4.541 | 16.548 | .239 | 81.52% |
| Hybrid | 8.575 | 3.901 | 3.810 | 13.839 | .249 | 70.80% |
| Fixed expanded set rule | 4.699 | 2.225 | 3.028 | 8.327 | .124 | 37.32% |
| Proposed revision | 3.953 | 1.927 | 2.851 | 6.965 | .072 | 31.28% |
| Always the central sphere | 3.765 | 1.866 | 3.011 | 6.307 | .063 | 30.32% |
| Always the sphere mean | **3.659** | **1.840** | **2.717** | **6.220** | **.053** | 32.38% |

**Which part helped?** Compared to retuning after exactly the same rejection decision, supplying a sphere saved 4.010 mm [2.891, 5.214] with 23 wins. The best smaller-menu control ignored the measurement. Even the closest point on the three nominal-to-stiff segments missed the two-coordinate observation by at least 29.244 mm before noise. Across all 24 spheres the original menu was contradicted even with independent errors up to 2 mm per coordinate per reading. All 72 familiar cases were guaranteed to keep at least one original explanation. This separates these generated cases conditional on the stated errors. It does not prove that a real contradiction implies a sphere.

**What remained unsolved?** In 997 of the 1,944 sphere scenarios, the three new models also failed the tolerance. Nine specimens never had a compatible proposal and 16 had at least one contradiction. The primary rule incurs the full error from its forced answer. The more cautious rule that reverted to the original mean without a match scored 4.937 mm. Even among these simulations, a forced choice should not be used as a safety decision.

## Would a broad fixed model suffice?

| Policy | Sphere | Familiar supports | All four equally |
|---|---:|---:|---:|
| Original nearest | 7.017 | **3.081** | 4.065 |
| Retune on rejection | 7.963 | 3.425 | 4.560 |
| Sphere mean regardless of reading | **3.659** | 6.103 | 5.492 |
| Always pool all six, nearest | 4.855 | **3.081** | **3.524** |
| Proposed revision | 3.953 | 3.425 | 3.557 |

On spheres the proposed revision saved 0.746 mm [0.097, 1.490] relative to the best fixed expanded rule with 11 wins, missing both the 1 mm and 16-win margins. Ignoring the reading and averaging just spheres scored 0.294 mm better on that subset. Across all four conditions the proposed procedure lost 0.033 mm to the nearest fixed six-model rule. The paired gain interval was [−0.219, 0.164]. The latter missed fewer virtual camera points (22.17% against 28.11%), while the proposed rule had a lower Brier score (.086 against .110).

The [pointwise convex oracle](checks.csv) can use a separate mixture at every marker and instant with full knowledge of the outcome. The material library's optimal mean error lies in [3.876, 3.922] mm. Adding the archived predictors widens the options, giving [3.491, 3.616] mm. These are numerical lower and feasible upper bounds, distinct from confidence intervals. The revised method does not beat these oracles. Such rapidly changing combinations need not obey a single model or be realizable without future knowledge.

## Evidence and cost

The [paired effects](effects.csv) compare each sphere with empty space at identical settings. Contact exceeded 5 mN on at least one integration step in 106 of 144 interventions. Across all 144, mean displacement was 4.104 mm. All 24 reverse motions had zero contact and zero displacement difference. All 24 carry motions had contact, averaging 9.589 mm of displacement difference. All cases count.

[Timing](timing.csv) sums CPU seconds over workers and their direct simulation children. Reusing the earlier archive avoids 135.33 seconds of historical simulation. Preparation, fitting and issuing all alternatives used 0.38, 0.33 and 1.14 seconds in addition to shared forward calculations. The original, retuned and sphere batches used 145.94, 144.57 and 146.79 seconds respectively. Reference generation used 178.42 seconds and score computation including verification used 13.73 seconds. Independent replay checks and scheduling overhead are additional. All [384 numerical records](quality.csv) passed. Reference penetration was under 0.34 mm, peak reaction below 1.83 N and the minimum new clearance above 15.63 mm.

Use `python3 -m scripts.check_expansion` on a CPU with NumPy to recompute the selections, mixture and decision statistics. [Sensor residuals](sensors.csv) index the three nominal, three retuned, three sphere, three empirical and three blended predictions in that order. [Subset scores](subsets.csv) encode those indices as bits. [Segment fits](segments.csv) cover the 25 distinct change-error pairs with multiplicities 1, 2, 3, 2 and 1 per coordinate. [All 2,112 forecasts](motion.csv), [decisions](verdict.json) and [commitments](receipt.json) are included. Regenerate from the [locked instructions](../../docs/expansion.md#reproduction) to recheck the trajectories, projection bounds and numerical diagnostics themselves. These checks do not establish independent custody of the simulator.
