# Compare two moves when the sensor zero is uncertain

A height gauge can have a stable offset. Reading the same point along the same axis after two reset moves makes their difference independent of that offset. The lab searches the proposed motions for pairs whose readings separate physical explanations that disagree about action costs. A single answer may still be compatible with several models.

## Reproduce the example

1. Open the 3D laboratory on the original synthetic harness, select **P5**, choose **Plan** and leave the target at +95 mm. Choose **Compare moves → Compare two readings**.
2. Set the shared zero limit to 25 mm, all other errors to 2 mm per reading and the contact penalty to zero. In this example the largest unresolved difference in extra cost is **7.39 mm** before any reading. It stays at 7.39 mm for the best single test and drops to **5.27 mm** for the best pair.
3. The lab selects **Pull** followed by **Move left**. For each, inspect absolute Z at frame 161 (1.610 s). Use a fresh reset for each motion and maintain the instrument registration. **Save paired test** before previewing. Preview opens the selected motion and changes the displayed experiment.
4. Leave Model 1 selected and press **Simulate both readings**. It gives about 189.19 and 256.15 mm. Models 1 and 3 survive. Both favor **Move left**. The worst extra cost of that choice among these survivors is zero. The actual target can still be far away.
5. Add 15 mm to both readings. **Check the two readings** preserves the same explanations with different possible zeros. Change just the first reading to 999 mm. No active model can explain this pair. The lab withholds its selection. Check the scale, timing, offset, mounting and model coverage.
6. Raise **Other errors** to 80 mm. The original pair no longer improves the worst disagreement. Changing a limit clears the old readings. Try a smaller uncertainty only when it is supported by a separate calibration.

The synthetic answers test software behavior. This screen cannot establish that a move is safe or executable. A real measurement requires an independently repeatable reset, the same marker, the same coordinates, and known bounds on all errors. A change of support between the tests or sensor drift can invalidate the comparison.

## What the result means

The solver uses every positive-weight mechanical member independently. The relative weights do not determine compatibility. Models excluded by a zero weight are outside this calculation. For model $i$ and move $a$, cost is the mean final miss plus the contact price times the modeled fraction of final frames in contact. Extra cost $R_{ia}$ subtracts the cost of that model's best listed move. The difference between two models is the largest absolute difference of their extra costs across all listed moves.

Each candidate is a proposed reset motion, one measurement at the selected point and an axis. Candidate times are 36%, 70% and 100% of the proposed motion after initialization, rounded to frames. Select two distinct motions on the same axis. For readings $z_1,z_2$ and predictions $x_{1i},x_{2i}$ the lab retains model $i$ when these three intervals have a common point.

$$
[-B,B],\qquad[z_1-x_{1i}-e,z_1-x_{1i}+e],\qquad[z_2-x_{2i}-e,z_2-x_{2i}+e].
$$

$B$ bounds the shared offset. The per-reading allowance $e$ must include model error, timing error, residual reset differences and instrument noise. The chart shows the possible second reading minus first, with half-width $2e$. The full calculation also enforces the original absolute offset limits.

The lab minimizes the largest extra-cost difference between any two models that could still explain the same readings. It breaks ties by lower sum of unresolved differences, then stronger minimum and total separation. The [overlap calculation](offset-test.md#a-common-sensor-zero) is exact for a finite menu and the stated bounds, up to numerical tolerance. When two answers could be identical, the saved plan can include explicit readings and two admissible sensor offsets that demonstrate the ambiguity.

The proposed move minimizes worst extra cost over the survivors. When several survive, their parameter estimates can still disagree, including about contact. Reducing disagreement need not improve a decision. The comparison ignores the cost of acquiring two measurements. Use the separate [one-bit instrument](instrument.md) to price one yes-or-no answer against a randomized baseline.

## Recheck a saved pair

The comparison contains fitted numeric worlds, initial geometry, grip commands, uncertainty assumptions and any readings you applied. Keep it local. From a checkout with NumPy and a C++17 compiler use new destination filenames.

```sh
make
python3 -m forge.offset work/paired-test.json
python3 -m forge.offset work/paired-test.json --motion first --out work/first.world.json
python3 -m forge.offset work/paired-test.json --motion second --out work/second.world.json
python3 -m forge.offset work/paired-test.json --motion move --out work/chosen.world.json
```

The checker regenerates every proposed motion using native mechanics, recomputes the sensor table, searches the choices again and verifies the retained set. In the JSON, indices start at zero. The ambiguity witness uses indices within `active`. The retained indices refer to the original member list. A plan saved without readings exports the best no-reading move by default. A contradiction blocks that move export. The two tests can still be exported for review.

An exported world keeps the original alternatives and weights for editing. It contains the selected motion and no recording. It does not reinterpret the survivors as calibrated probabilities. The paired [simulation protocol](offset-test.md) uses the same observation geometry with a motion-disagreement objective and also tests an independently measurable reset reading.
