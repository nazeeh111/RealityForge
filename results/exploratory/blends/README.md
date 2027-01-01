# Would perfect hindsight rescue the old forecasts?

**An exploratory test on the completed [contact experiment](../../expansion).** On the 24 simulated spheres the issued revision scored 3.953 mm. Even fitting a different convex mixture of all the old forecasts to the true outcome of each movement could not get below 4.6215 mm on average. Admitting sphere forecasts changes that limit. So does letting the weights vary independently at every marker.

This calculation uses all the hidden responses. It bounds what reweighting these particular curves could achieve. It cannot rule out re-solving the equations at different parameters, negative weights, an adaptive learned predictor, time warping or different observations. Only the original predictions and success tests were frozen before the study.

## Relaxing one restriction at a time

| Mixture available to a hindsight fit on spheres | Mean position error in mm | Issued revision wins |
|---|---:|---:|
| Six familiar mechanical responses, one blend over six movements | 4.73848–4.73855 | 17 of 24 |
| Add empirical responses, one blend over six movements | 4.73712–4.73719 | 17 of 24 |
| Same, a separate blend per movement | 4.62150–4.62157 | 16 of 24 |
| Same, a separate blend per simultaneous 3D pose | 4.13287–4.13302 | 15 of 24 |
| Same, separate blends for every marker and tick | 3.490–3.616 | At least 8 of 24 |
| Include spheres, one blend over six movements | 2.65065–2.65073 | 0 certified |
| Include spheres, a separate blend per movement | 2.10946–2.10953 | 0 of 24 |

The first two columns describe nested hindsight permissions, with separate weights for each cable and fixture. Each range encloses the **mean optimum for this sample** using floating point lower bounds and feasible upper bounds, rounded outward. These are numerical brackets. Only cases where the issued error beats the lower bound count as certified wins.

The per-motion gain against the lower bound averaged 0.668 mm, descriptive 95% paired percentile interval 0.096–1.307 mm, with eight losses. Allowing a new mix for each pose left 0.180 mm [−0.377, 0.799], with nine losses. These intervals resample the 24 whole objects 20,000 times with seed 229401. The pointwise oracle from the original study can do better still, though it need not construct a consistent cable. Over **all four conditions**, even the old library using one blend for the six actions reached 2.4854 mm in hindsight against 3.5573 mm for the issued revision. The evidence is specific to the missing contact class.

## Derivation

At marker and time $s$ let $e_{si}$ be model $i$'s XYZ position error in mm. For any simplex weights $w$ (nonnegative and summing to one) and vectors $u_s$ of length at most one,

$$
 \frac1N\sum_s\left\|\sum_i w_i e_{si}\right\|
 \ge \sum_i w_i\frac1N\sum_s u_s^\top e_{si}
 \ge \min_i \frac1N\sum_s u_s^\top e_{si}.
$$

The right side can exclude every convex blend with one fixed weight vector, even a vector chosen after seeing the answer. Separate movements or poses give separate instances of this inequality. Any feasible blend gives an upper bound. We take the directions of a trial mixture's residuals, shrinking near zero. The optimizer can fail to close the gap without invalidating these inequalities. The first six members are mechanical, the next three are empirical. Adding a half-mechanical, half-empirical prediction cannot enlarge this hull. The expanded library also includes the three nominal sphere placements.

The [Python solver](../../../forge/hull.py) iteratively reweights squared errors, optimizing each quadratic on faces of a simplex. The [C++ solver](../../../native/instant.cpp) transfers mass between two members at a time with a line search. Each calculation separately verifies the lower and upper bounds. The largest gap in 2,016 whole-motion fits was below 0.0001 mm. Of 91,584 individually checked frame fits, 294 had gaps wider than 0.01 mm, up to 0.439 mm. We retained them with their actual bounds. The two analyses took 26.40 and 14.08 CPU seconds after archive setup and verification.

## Reproduce

Use `python3 -m scripts.check_blends --details` for the public arithmetic. The [weights and projections](bounds.csv) give lower tests and feasible errors for all three libraries. For the per-pose result, [frame summaries](frames.csv) give bounds, peak gap and counts per movement. Neither file contains a trajectory. To verify them from scratch, first reproduce the [frozen responses](../../../docs/expansion.md#reproduction), then run

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
make -f native/instant.mk
python3 -m scripts.trace_bounds
python3 -m scripts.frame_bounds --out work/curve-audit/frames
cp work/curve-audit/frames/frame-receipt.json work/curve-audit/frames/frames.csv work/curve-audit/
python3 -m scripts.check_blends --report work/curve-audit --study work/expansion/test/results --raw work/expansion/test --details
```

Use fresh output directories. The frame generator calls the separate Python checker on every C++ proposal. The `--raw` path additionally recomputes all whole-motion projections and weights' errors against the archived positions. Computing device and numerical libraries can affect the exact bounds. The [interactive contradiction tool](../../../docs/witness.md) has a different objective. It diagnoses the worst error on a coordinate and permits one constant residual shift.
