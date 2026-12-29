# Can the video comparison answer its question?

Before opening the 25 test cases, three independent AI reviewers examined the [video protocol](video.md), source and its connections to the table experiment. They had no access to footage, estimates, scores or reference tracks. The following changes and counterexamples came from that review. This is a design check, separate from human review or replication.

## Vision

Five black dots on white can outrank actual fixture candidates. Require both a contrasting center and a minimum plate score, and reject the isolated dots in a synthetic test. A failed first image previously cut the stream short, making an invalid clock look like a failed reconstruction. Consume and validate the whole movie even then, record elapsed time and check its length during scoring. A failed angle reference at sample 1 remains a warning. Crops touching the frame boundary are flagged. A clipped evidence ray now incurs the full penalty. Neither a warning nor a successful reading certifies the identity of a cable or fixture.

## Mechanics

The visual fit formerly computed estimates for the entire sequence with weights learned at the end of the opening action. Only the suffix would have been scored. Replace that retrospective history with the common uniform forecast through sample 16 in every fitted arm. Compare the 24-setting mixed fit against 24 settings within each law as well as the eight-setting variants. Motion accuracy cannot identify sliding forces or distinguish all these parameter values.

The solver can stop at a stationary straight configuration under symmetric shortening even when a bent shape has lower energy. A decrease test alone cannot rule this out. Keep the baseline fixed. A failed alternate route or degenerate numerical solve carries its own penalty. A rejected alternative does not erase a valid primary estimate.

## Experimental design

Export a separate calibration manifest. The predictor only needs the eight previous takes, the map and the test film. The table preparation process and the video predictor have different permissions in the protocol. A separate verifier checks that both have finished issuing estimates before opening the comparison. Neither process has independent external custody.

The 36 points outside the allowed addresses define the primary optical replacement test for both position and one-second motion. Also report all 56 free points and keep the deformation guard on all edges. This arm compares the same correction algorithm at 12 fixed sites. The larger comparison over 48 choices belongs to the [table study](board.md). The mask cannot exclude a second wire in the same pixels.

The [tests](../tests/test_video.py) exercise these distinctions. The [independent score check](../scripts/check_video.py) recomputes the decisions from per-recording statistics and compares the three reference rows with the other study.
