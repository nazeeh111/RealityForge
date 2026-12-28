# Additional vision review before the second snapshot

An independent AI-assisted reviewer inspected the implementation, development statistics and analytic fixtures without access to the second image. The reviewer identified three issues affecting interpretation and reproducibility.

- **V5. Complete score.** The initial image crop had a size limit and could omit predicted pixels. The final estimator tiles a rectangle covering the projected bounds of every tube segment. The analysis persists the source-only decision before beginning the separate goal reconstruction and search. The tests include a large projection and an injected planner failure.
- **V6. Camera visibility.** Distance to a mathematical tube can reward a hidden back surface. The first intersection of an optical ray is now evaluated separately, with miss counts and a bounded absolute depth loss charging misses one diameter. A synthetic centerline shifted to the wrong side of a measured point gives zero radial discrepancy on the central ray but the full diameter in visible-depth loss. An additional control shares the proposed lateral recentering and smoothing while replacing its variable depth offset by a constant radius. Replacing withheld values with zeros and NaNs preserves all four curves and the estimated frame.
- **V7. Contact ambiguity.** The development tube extended below the fitted plane. The plane gives a hypothetical orientation only. The search runs with no contacting plane by default. A numerical diagnostic reports signed clearances, goal length and endpoint inconsistencies, imposed-point errors, and worst extension and compression across the retained motion. Tests deliberately request an incompatible length and verify each selected action against its original simulator.

## Review of the post hoc static fit

An independent AI mechanics review checked the inequality, last-grip elimination, implementation and summary tables. It did not access the private poses or reproduce the simulation. It found no error in the inequality and identified three interpretation and provenance issues.

- **R1. Source identity.** The analysis used to record a fixed reference report digest irrespective of the supplied pose. The revised program hashes the bytes actually parsed and a regression test changes the input. Recomputing all eight brackets left the values unchanged.
- **R2. Contact sensitivity.** Report maximum sampled extension and replay penetration alongside initial clearance. [Repeat the selected path](shape-planning.md) with three hypothetical planes and identify the one conflicting with a prescribed grip. There is no independent plane or force measurement.
- **R3. Grip identities.** The user interface and documentation now distinguish the lower bound on a full grip match from the two bounds on mean interior error. The displayed displacement radius is approximate. The calculations use the stored value.
