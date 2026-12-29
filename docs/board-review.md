# Checks before opening the four-cable test recordings

Three independent AI reviewers examined a fixed [study](board.md) snapshot before the 25 held-out takes were downloaded. The reviewers were restricted to the protocol, source, inventory, and test code. None could verify the upstream tracker, the measured scale, physical sensor timing, the independence of recordings or the novelty of an entire field. This is a technical challenge to the design. It is separate from human peer review or laboratory replication.

## Vision

**A scan can see another wire.** A point whose identity was never requested can still occupy the sampled pixels. Keep the declared 36-point mask, report overlap, and add a common stricter subset. Discard a point for the whole recording if its projection comes within eight pixels of any possible queried strip at any query tick. Compare exactly the same remaining points for each policy. Projection error, shadows and the original tracker can still couple the observations.

**Landmark displacement and optical intersection can disagree.** A vertical line at zero intersects the wire `y = x − 20` mm at −20 mm, even though a tracked landmark on the wire at (20,0) has zero vertical displacement. The [post-seal diagnostic](../experiments/board/ray_audit.py) reports intersection multiplicity, disagreement for unique crossings and cases where a different projected wire was closer. None proves an identity swap.

**An edge can look like a ridge.** A one-sided dark step in a padded scan previously gave a 42.5 mm reading. Reject clipped strips and require bright support on both sides. Record failed fixture references, rejection counts, longest holds, clipping, and the discrepancy between linear and quadratic displacement maps. A pure translation test exposed a 0.000000050 radian numerical rotation in the interpolated peak. Double precision in the spectrum removes it at the test tolerance. Replay every policy in isolation, including all projected and smoothed outputs.

## Mechanics

A static choice from several laws can select just one law. A configuration switch can change only a coefficient. Report the selected grid indices, count both types of transition separately, and count only transitions after the first scored choice. To claim a switching gain require an actual law change in at least 16 of 25 recordings and the accuracy and response gates. Add a latch at sample 2 and three within-family selectors with their own 24 candidates. Test the corrected output of these selectors and a corrected fixed menu as well. A constant choice must reproduce the latch.

The inferred hub turn now uses one average over lead-specific weights. The optional MuJoCo comparison checks that both initial turns are zero and refreshes derived body positions after stepping. Preserve the first nonzero warning index. The model can switch hypotheses about support. No force or slip sensor is present.

## Experiment

- Fit a zero-turn physical residual when the deployed ridge model has no current camera input. The earlier arm erroneously subtracted a camera-conditioned rollout when fitting this correction.
- Apply the alignment prior to the first local cost before permitting a transition. The earlier implementation could start at historical indices 5 or 6. Flat costs now select index 0.
- Count projected crossings and 10 mm approaches separately, including numerical failures. Keep a separate failure measure for the first-pose geometry.
- Add a paired practical margin against the two tracked starts. Improvement over another reconstruction alone cannot justify replacing measured geometry.
- Condition every rollout on the realized endpoints up to the tick being estimated. Delayed angular evidence does not turn that estimate into a forecast of an unknown future command.

The [review tests](../tests/test_board_review.py), [data-boundary tests](../tests/test_board.py) and [dense mechanics tests](../tests/test_planar.py) reproduce specific counterexamples and check the revisions. Development uses the first eleven named recordings only. Initial choices and corrections based on these recordings are part of design and do not count as held-out evidence.
