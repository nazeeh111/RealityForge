# Can a better blend explain this recording?

A poor fit could come from the weights given to competing models. It could also come from one badly tracked point. Test both possibilities in **Inspect → Can reweighting fix this?** after a complete 3D replay. This calculation is retrospective. It never changes the simulation.

## A one-minute exercise

1. Open [RealityForge.html](../RealityForge.html) on the branching example. Leave the action unchanged. Choose **Inspect → Can reweighting fix this?**.
2. At the assumed 5 mm tolerance per coordinate, the best worst miss lies between **12.260 and 12.263 mm**. The lab allows one shared shift of the entire prediction in XYZ. It shows the size of that shift and the peak without it. A component bound is different from a 3D distance bound.
3. Choose a pair in **Inspect the evidence**. The playback jumps to the named frame and marker. Reopen the comparison to inspect the other member of the pair. Its percentage is a contribution to the mathematical lower bound, not a probability of bad tracking. The displayed forecast stays selected, even if it is a separate sensor-assisted trace outside the tested set.
4. Try 10 mm. Dropping the free observations of P13 permits a fit. Try 13 mm. A fixed blend fits without dropping anything. A 12.261 mm tolerance falls inside the numerical bracket, so the lab withholds a decision.
5. Select **Save private verification case**. The file contains the full reference, drives and models. Keep it private. Independent verification below recomputes the bounds without using the search code.

For **your own recording**, import a world with a reference or reconstruct a metric capture. Stay on the recorded action. Mechanical edits can change the result and disable the learned correction. Every supplied mechanical member is available, even one at zero prior weight. A saved correction contributes one additional curve at the saved weights. The test cannot recompute a nonlinear learner for every mixture. Sensor-assisted traces, changed actions and the separate loaded-beam solver are outside this check.

## Interpret the warning

A failure at tolerance $e$ means no single convex blend of those trajectories, even translated by any one constant vector, stays within $e$ of all **free** reference coordinates after the two initial frames. A success is an existence result, possibly using an implausibly large shift. Neither establishes physically realizable weights. The best weights have seen the entire response. Never use this diagnosis as a forecast score.

**If excluding one marker helps**, review that track, its identity and its time synchronization. If no one-marker exclusion can help, the explanation needs something else. **If one bad interval would have to be long**, a shorter isolated corruption of the free reference samples cannot suffice. Neither conclusion holds for a bad start, corrupted grip measurements, a calibration change, a clock fault or any error that also changes later inputs. A single bad detector update may affect many outputs. These tests localize evidence of disagreement. They cannot assign a physical cause.

### Example with a real recording

After `python3 -m scripts.real_lab`, open `work/real-lab/RealityForge-DLO2.html`. The issued forecast has 15.0665 mm mean 3D error. The following is a different objective, the smallest possible **maximum absolute coordinate** error on those same 3,984 free positions. The five stored forecasts include the fixed correction.

| Permitted post hoc change | Peak component error (mm) |
|---|---:|
| Best fixed blend and shared translation, lower to upper bound | 29.990–29.993 |
| Independent numerical minimization on unrounded values | 29.991662 |
| Also remove the most favorable one marker, P6 | 28.934–28.937 |

At 5 mm, three weighted pairs suffice to exclude every fixed blend. Two use Y at P8 frame 237 and P4 frame 320, each against P6 frame 484. The third uses X at P5 frame 284 against P7 frame 190. If the only error were one contiguous interval of corrupted free positions, that interval would need to cover at least 496 of the 498 scored frames. This one recording supplies no frequency estimate. The 5 mm setting is a demonstration assumption.

## Reproduce and inspect

```sh
make
make -f native/witness.mk
python3 -m forge.witness work/real-lab/recording.json --mm 5 --out work/dlo2.private.json
python3 -m forge.witness --verify work/dlo2.private.json
python3 -m scripts.check_witness work/dlo2.private.json
```

Use a new path for each output. To check the file saved by the browser, pass it to the last two commands instead. The verification command needs the mechanics solver alone. The optional last command solves a dense convex program on the unrounded errors by a log-barrier method with damped Newton steps. It is limited to 25,000 free positions.

## Why so few frames can rule out every blend

Let $r_{ij}$ be predicted minus recorded position for free position $i$ and model $j$. Let $w$ be nonnegative weights summing to one. For a given axis $d$, translating the whole blend by the negative midpoint of its extreme residuals minimizes the worst absolute error on that axis. Taking all axes together, the optimum is

$$
E_*=\tfrac12\min_w\max_{a,b,d}\sum_j w_j(r_{ajd}-r_{bjd}).
$$

Any feasible $w$ gives an upper bound. Choose any probability distribution over signed pairs $(a,b,d)$. The maximum is at least the weighted average of those pairs, which in turn is at least the smallest average over individual models. Halving this last number gives a lower bound for **all** $w$. The [C++ routine](../native/witness.cpp) searches a restricted matrix game, adding a worst pair at a time. Only feasible weights and pairs are trusted. This uses standard convex duality.

The lab rounds residuals to micrometres. Model weights and pair masses are integers summing to one million. The signed sums fit exactly in JavaScript's safe integer range and native 64-bit integers. Both bounds are rounded outward with an extra micrometre of slack for residual rounding. Numerical failure to find better pairs can widen the bracket. It cannot convert an uncertified candidate into a pass.

Only removing a marker that participates in a lower proof can invalidate that proof. Recheck each such deletion across the whole recording. For time localization, find one proof as early as possible and another as late as possible by searching prefixes and suffixes. If the first ends at $a$ and the second begins at $b>a$, corrupting one interval must touch both, covering at least $b-a+1$ frames. Validity needs only two verified contradictions. Search does not certify the largest possible span.

Verification checks the measurements against the prescribed positions and measured entries of the starting poses. It replays the physical members and recomputes the inequalities. It cannot authenticate the recording or establish its original acquisition date. For a test that collects more information, use the [missing-support experiment](challenge.md) or [compare a separate repeat](repeat.md).
