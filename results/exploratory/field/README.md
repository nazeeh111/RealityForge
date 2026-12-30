# A few missed wires dominate the mean

**Retrospective evidence on one rig.** Four opening images and the earlier test scores informed these changes. The [registered result](../../video) remains unchanged. These are the same 25 movies. The [procedure](../../../docs/field.md) describes the additional assumptions and the separate price of an external XY reference.

## Start with better image evidence

One lead was much lighter than its neighbor. The original solver could follow a darker line for much of the cable. We retained its route search, physical model, calibration, grip paths, optical turns and archive correction. Only the input to the frame-zero search and ranking changed. The new C++ operation compares a pixel to both sides of a thin line.

- Average opening error fell from 11.123 to 6.894 mm. Motion error fell from 19.365 to **14.295 mm**, with 18 wins. The median motion gain was 0.090 mm. Individual changes ranged from 8.064 mm worse to 52.120 mm better. The two largest gains were 52.120 and 49.556 mm.
- Outside the four pilot takes, the corresponding motion means were 15.401 and 12.349 mm. These 21 recordings were also part of the earlier reviewed benchmark. Neither subset provides fresh validation.
- Using the weighted mean of plausible routes gave **13.663 mm**, better than the joint selection on 18 takes. The independent and joint selections tied. Keeping competing shapes is useful here, but a coordinate average can violate length or merge distinct physical routes.

## Follow one feature at a time

Each comparison below uses all 36 nominally unqueried locations. Each line reads just one signed offset, or misses. A burst uses 12 at a time, discarding a final incomplete block. The original and new detectors share the camera and the tracker may use neighboring pixels.

| After the new starting trace | Position, mm | One-second change, mm | Edge vectors, mm |
|---|---:|---:|---:|
| No line measurement | 14.786 | 2.998 | 5.437 |
| Original correction on the new start | 13.660 | 3.114 | 5.181 |
| New correction on those exact same lines | 13.202 | 3.368 | 5.078 |
| Move line to corrected point | 13.123 | 3.367 | 5.065 |
| Move only along the normal | 13.097 | 3.371 | 5.088 |
| Hold basis at initial pose | 15.117 | 3.675 | 5.599 |
| Remove the edge-extension penalty | 15.294 | 3.970 | 5.511 |
| Measure twelve sites in bursts | 13.262 | 3.325 | 5.073 |
| Select by estimated variance reduction | 14.112 | 3.351 | 5.274 |

Edge vectors use all edges. Cycling with the moving basis beat its frozen-basis control on 21 takes and the unconstrained version on 23. These comparisons change the estimator and where it searches. Moving the line itself added just 0.079 mm relative to the same estimator with unmoved lines. The best fixed address reached 13.901 mm. The relative gain was under 10% and one-second change error grew. Even compared to no readings, that change increased by 0.370 mm, beyond the earlier 0.25 mm guard. Against the original workflow including its own cycle, the gain was 5.983 mm on average but only 14 of 25 takes improved.

Of 3,933 moving-line attempts, 3,488 returned a reading. For 42 returns the reference wire had no crossing inside the line and for 86 a different wire had a closer crossing. The categories overlap. Of 190 attempts where the original unshifted line missed the intended wire, only 13 now had one matching intersection, a return within 10 mm and no equally close or closer alternative. The active selector acquired only 2,178 readings. Predicted variance alone can favor a hard-to-read point.

## Change the reference frame, keep the mechanics

A single initial hub XY from the tracker reduced average fixture disagreement on the other four plugs from 4.697 to **1.923 mm**, improving 20 takes. The average discrepancy between pairwise fixture distances remained 1.258 mm. After alignment the unused plugs on the middle date still differed by 3.471 mm on average. This challenges a pure translation explanation. Either stream may be biased. The per-take table includes alternative single-grip checks, mean signed early and late residuals and least-squares trends over X, Y and normalized time. The latter are descriptive and confounded.

For the new joint route, adding this point reduced average motion error over 56 free locations from 14.295 to 12.319 mm. With moving-line feedback it reduced 12.692 to 10.777 mm. One-second displacements, edge vectors and predicted image positions stayed fixed. Alignment changes absolute position error without improving physical motion.

## Recheck the evidence

The [app instructions](../../../docs/table.md#diagnose-a-four-lead-replay) walk through one of the pilot failures. The command `python3 -m scripts.check_field` verifies all 1,300 scoring cells, including alignment invariants, original estimates, observation budgets and leave-pilot-out means. The [comparison flags](comparisons.json) apply earlier thresholds descriptively. A true flag here is exploratory.

[All takes](takes.csv) · [Means](means.csv) · [Reference checks](alignment.csv) · [Line readings](readings.csv) · [Costs](costs.csv) · [Receipt](receipt.json)

The extension used 207.93 process and 104.52 child CPU seconds including 89.40 for isolated policy replays and prefix auditing, 85.05 for scoring, 11.74 for openings and 3.36 for forecasting before sensing. The sensing stage includes all schedules and repeated video decoding. Earlier measurement and calibration costs are separate. Summed wall time under contention was 9,254 seconds.
