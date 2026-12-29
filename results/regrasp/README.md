# What helped after the grip moved?

The [registration](https://github.com/nazeeh111/RealityForge/commit/69cba352d87ded0649922da0efce6cd4dff51473) covers 74 further motions of two familiar harnesses. Earlier failures on 30 distinct motions of these objects **guided the design**. Each predictor knew the tree, two starting shapes and the three imposed positions through the current tick. Only eight earlier end-grasp takes per specimen and an already fixed development bank were available for estimation. The measured inputs are grip paths. Forces and axial roll are unknown.

**The primary test missed its 3 mm margin.** Initializing equilibrium at the observed loaded pose reduced mean downstream position error by 2.787 mm (22.31%) against the best of 69 prespecified rivals. It met the other criteria. Both objects improved, by 4.680 and 0.895 mm respectively. Four of five acquisition groups improved. One lost 0.148 mm. Leaving out one group at a time and reselecting the rival gave gains of 2.266 to 3.089 mm. The two specimens are the units of averaging. Clips can be adjacent. This range is a sensitivity check and cannot quantify transfer to an independent population.

This new predictor has a fixed graph. The reference pose, the rule for carrying orientation through the trunk, and a penalty on relative movement next to a grip can all be changed within it. In particular, refreshing only the preferred lengths and their associated weights came within **0.304 mm** of the full model. That comparison failed on one specimen. The result does not isolate a gain from structural discovery.

## Position, deformation and response

All values below are mm. The primary **downstream** set excludes the imposed points, the short tail and the next point past the near grip. The tips are those of both side arms. Motion is the error in downstream displacement over 100 ms. Edge compares downstream segment vectors.

| Same two full starting poses | All free | Downstream | Tips | Motion | Edge |
|---|---:|---:|---:|---:|---:|
| Rigid yaw transfer | 46.96 | 43.93 | 51.53 | 3.51 | 16.53 |
| Temporal convolution | 64.43 | 41.58 | 51.26 | 3.28 | 20.78 |
| Earlier revised hybrid | 49.88 | 44.19 | 72.24 | 5.43 | 21.35 |
| Cubic interpolation and distributed roll | 20.01 | 25.28 | 30.02 | 2.29 | 10.18 |
| Best rival, earlier lengths and curvature | 10.34 | 12.49 | 16.40 | 1.33 | 6.76 |
| Refresh length metric only, best penalties | 8.23 | 10.01 | 14.90 | 1.32 | 4.71 |
| Loaded with local rotation | 11.50 | 14.29 | 27.25 | 1.52 | 6.95 |
| Quadratic response about loaded start | 9.63 | 11.86 | 18.19 | 1.55 | 5.69 |
| **Loaded, distributed roll** | **7.95** | **9.71** | **14.91** | 1.33 | **4.62** |
| Loaded with projected learned residual | 9.91 | 11.12 | 16.75 | 1.42 | 4.54 |

**Two response ablations passed.** Distributing rotation between ends instead of using the best simpler arm rule reduced mean tip error by 12.347 mm (45.3%). The gains were 15.461 and 9.233 mm by specimen, positive in all five groups. The full nonlinear solve beat the best local expansion by 2.153 mm (18.2%) downstream. Adding the learned residual after projection increased error by 1.408 mm. The two temporal checkpoint selectors independently chose epochs 60 and 160 on their respective objects, yielding the same forecasts for both selectors.

The central model’s first and last 100-step downstream errors were 3.79 and 13.00 mm. The near marker moved up to 416 mm from its start. The far pair moved at most 9.8 mm. The model uses the current drive independently at each tick. Larger late errors can reflect larger moves and unmodeled history. No angle wraps occurred. Active spans with a predicted endpoint changed length by up to 2.85% in the estimate and 9.14% in the tracks. The largest last optimization step was 1.35 mm. Increasing the solver from 12 to 96 iterations raised downstream error to 10.25 mm. A lower objective can yield a worse prediction.

## A missing starting point

With P6 removed in both starting frames, the two-pose Gaussian reduced the hidden position error from 17.52 to 11.23 mm compared with the best independent prior (35.9%, 6.350 and 6.230 mm by object). The completion criterion passed. It gave 10.17 mm downstream error. Propagating the twelve moment-matched starts and averaging gave effectively the same downstream error.

The fitted uncertainty was too small. The squared covariance-normalized error of the six-dimensional missing position pair had median 56.24. Even its minimum, 18.27, exceeded the expectation of 6 for a correct six-coordinate mean and covariance. When allowed one simulated projection of the sample-1 point, the proposed axis gave 9.97 mm initial error versus 9.45 mm on the best fixed axis, Z. **The observation design failed.** The prior can improve the point estimate while providing poor uncertainty for choosing a measurement.

## A camera decision that reveals model mismatch

The [planning test](../../docs/roll.md) precomputed shutter times from the supplied drive. A query could use just one bit from the recorded tip at frame 49. Only frames 50–499 were eligible. The table reports excess distance over the closest recorded approach and the excess of the squared distances. The model bound is on the latter. Actual costs weight the two specimens equally. Model bounds are simple means over available plans.

| Decision | Queries | Actual mm | Actual mm² | Model bound mm² | Exceeded |
|---|---:|---:|---:|---:|---:|
| Nominal | 0 | 3.254 | 562.63 | 804.44 | 30/74 |
| Guard against constant roll | 0 | 4.303 | 744.06 | 702.00 | 36/74 |
| Zero-threshold bit | 74 | 4.409 | 774.57 | 326.04 | 41/74 |
| Designed threshold | 47 | 3.752 | 675.09 | 114.63 | 43/74 |

The optimized policy cut its modeled worst regret while losing 0.497 mm to nominal timing on average. Numerical threshold search error was bounded by 0.112 mm² under the model. Even fitting the true tip at every step with an independent, unrestricted roll leaves 7.97 mm of mean tip error under the specified trunk and rigid-arm assumptions. Approximately 4.83% of tip samples fell outside the 20° sensitivity ball. Neither a fixed unknown roll nor a 3 mm observation bound is assured. No physical camera trigger was executed.

## Checks and cost

The [receipt](receipt.json) has no exact 25-sample matches to the earlier set or among new targets. All 8,510 trajectory-method pairs and 296 scheduling choices were present. No numerical failures, no nonzero deterministic prefix differences and no neural differences above 0.00005 mm. The custody check is local to one operator.

On a shared arm64 CPU, preparation inside the two subject loops took 7.87 CPU seconds. Reconstruction shared across controls used 0.135 s, the four physical searches about 7.1 s, and the complete non-neural pass 80.83 s. It includes 0.201 s total for the 74 main solver calls and 2.65 s for planning. The neural pass took 18.56 CPU seconds including training. Scoring and source checks used 57.99 s inside the scorer. Elapsed times from shell launch through exit were 212 s for preparation, 2,133 s for the first predictions, 358 s for the neural pass and 1,517 s for scoring. Heavy host contention makes these elapsed times machine-specific. They exclude method development and the earlier source download.

Run `python3 -m scripts.check_regrasp` to recompute decisions from [scores](scores.csv), [group summaries](means.csv), [physical diagnostics](diagnostics.csv), [camera choices](camera.csv) and receipts. It checks the [trajectory](decision.json) and [camera](camera.json) decisions separately. A complete [rerun](../../docs/regrasp.md) requires the original recordings. [Try an individual motion](../../docs/loaded.md).
