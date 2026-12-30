# Can a moving ruler keep a faint wire in view?

**Exploratory reanalysis.** We designed this after scoring the [two](board.md) [registered](video.md) studies of the same 25 takes. It cannot repair their failed decisions or count as an independent replication. We inspected four opening images and piloted a local-contrast transform on the same four cases, including large errors. Their recording IDs are 20261021_170550, 20261026_125511, 20261026_130441 and 20261028_101001. The pilot used opposite pixels with periodic boundary conditions. The released code ignores the six-pixel border. We also looked at grip translation errors for all takes. Further evidence requires new recordings.

## What changes

1. Keep the eight calibration movies, optical projection, video-only fixture estimates, delayed turns, hypothesis generator and motion correction from the original study. In the first image only, measure how much darker a pixel is than both neighbors six pixel steps away along each of four axes (each diagonal step has length $\sqrt 2$ pixels). Take the maximum positive difference $d$ and use $\max(20,230-3d)$ for path finding and ranking. An isolated edge has little two-sided support. Two nearby wires can still exchange identities. The primary unmonitored estimate is the top joint route with the earlier hybrid motion model. Compare the original joint route, the pure rod, a weighted average of the new routes and independent per-wire selection.
2. Separately test one delayed line of 97 intensity samples (rounded pixels can repeat) per tick, from tick 2 through the penultimate tick, at the same 12 nominal material addresses and ±48 mm extent as before. Reuse the detector unchanged. A missing return consumes the attempt. The reading from $t$ first affects $t+1$. The primary policy cycles through the 12 locations in steps of five, starting at the first site on lead 0. The new sensor centers the line at the full corrected point, with the normal still determined by the uncorrected pose. A separate arm moves it only along that normal. A detector measures a crossing of an intensity ridge. It cannot identify a material point or prove the lead identity. It can follow a growing error beyond the original field of view or lock onto a different wire.
3. For each method score both unmodified predictions and predictions translated by a **single additional measured XY coordinate**, the center of the common hub at tick 0. Apply the same shift to every point and every time. This does not change the image, beam search, driver deltas, material assumptions, inferred bends, angle histories or choice of rays. It cannot fix rotation, scale or drift. The second condition costs one tracker point and must be identified as such. A fixture disagreement can reflect an error in either coordinate system. The reference is itself estimated.

## State and actuation

For each lead, remove the two prescribed ends. Let $D$ map the remaining 28 displacement coordinates to 15 first-order edge extensions along the current unmonitored forecast. Let $H$ measure the three normal displacements at points 4, 8 and 11. The unconditioned covariance in square millimetres is

$$
K=32^2 (WW^\top\otimes I_2)+I_{28},\qquad W_{jk}=\sin(\pi jk/15)/k^2,\quad 1\le j\le14,\ 1\le k\le7 .
$$

Condition on soft zero incremental extension with scale 2.5 mm. Define

$$
C=K-KD^\top(DKD^\top+2.5^2 I)^{-1}DK,\quad S=HCH^\top,\quad B=CH^\top S^{-1}.
$$

The 28-coordinate correction is $B a$, where $a$ stores the three normal shifts in mm. Thus $HB=I_3$. This prior models displacement error. It enforces neither exact inextensibility nor contact. The unmonitored dynamics remain unchanged. Recompute the basis from the current pose. Begin at sample 2 with zero mean and covariance $S$. Before each subsequent prediction, multiply the mean by $\rho=0.992$ and set $P\leftarrow \rho^2P+(1-\rho^2)S+I_3$. Each accepted reading measures a single component of $a$ with assumed noise of 4 mm. Add the scan-center shift to the measured offset before a scalar Kalman update. After all readings for a tick, clip the updated mean componentwise to ±72 mm. This makes the resulting uncertainty heuristic. Do not condition on missing returns.

Compare with the same filter at each fixed address, simultaneous bursts of 12 every twelfth tick, and greedy selection maximizing estimated reduction of variance at the nine excluded sites per lead. For a batch, set all scan origins before updating. The original filter and the new filter with unshifted rays see the exact same offsets. Independently remove extension conditioning or hold the basis and normals fixed at sample 1. Fixed-site comparisons give the rival the best global site after seeing the data.

Preserving the three scalar shifts between ticks transports a displacement in a changing basis. Turning the shape turns the basis. A nearly folded-back point can have an ill-defined normal. The active policy computes a one-step proxy before this basis moves, ignoring missed returns. The fixed-frame and unconstrained controls change the estimator and hence where the sensors look. A separate diagnostic after all predictions counts intersections of the actual search lines with the reference polylines. A closer hit on another cable is evidence of ambiguity, even if a detector returns a strong signal.

A constant alignment can improve position for any shared bias. Check the four unused plugs over time, each alternate anchor and all pair distances, and verify displacement and edge-vector invariance. Treat any improvement as sensitivity to a reference-frame choice. No part of this test identifies the actual source of a coordinate error.

## Accounting and reproducibility

Reproduce the [movie workflow](video.md) first. For the registered comparison retain its original report. The extension reads the sealed fixture path and turns from the movie estimator, the first movie frame and subsequently the requested lines. The operator can access all data on this computer. The predictor itself has no tracker input. Rebuild the calibration model and read every movie once more. Issue all forecasts before any new scores. Reconstruct each forecast from its own tape independently, check a shortened history and require matching numerical digests. The owner records the additional hub observation and computes scores only afterwards. This software separation cannot undo the earlier inspection of outcomes.

```sh
make -f native/contrast.mk contrast
python3 -m experiments.field.run
python3 -m experiments.field.score
```

For the three earlier development recordings, add `--base work/board-dev --video work/movie-dev --development --dest work/field-dev` to both commands and use a separate `--report` path for scoring. All private outputs belong under `work/`. Each receipt pins the methods and input digests.

Report all takes, recording dates, the nine later recordings and the 21 outside the pilot. Compare position on 56 free nodes for opening changes and 36 unqueried nodes for sensor changes. Include one-second displacement, edge vectors, last quarter, misses at 20 mm, projected proximity, peak extension and simulated inspection decisions. Compare all controls even if a simpler method wins. Use the earlier motion and optical margins as descriptive yardsticks only. Count sensor misses, reconstructions and computation, including shared costs from the earlier study. No new significance or independent-object claim follows from this reuse.
