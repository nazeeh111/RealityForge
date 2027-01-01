# Independent challenges and resulting changes

These were bounded, fresh-context reviews by separate AI agents. They were given read-only snapshots of selected source files and a scientific brief. None were human referees, external experimentalists or independent replications. The project lead adjudicated each issue. The conclusions below describe what was checked and which limitations remain.

## Experimental design

**E1. Time leakage.** The draft drew the training set before adding the second grasp regime. Selection now considers both regimes first. It applies a gap to matching acquisition names, or an adjacent-ID exclusion for the older source. We compare exact sliding windows separately. See the [partitioner](../benchmarks/split.py), [overlap audit](../benchmarks/audit.py) and [source receipts](../results/recorded/sources.json). IDs do not establish elapsed time. Different acquisition names might refer to related motions. One middle-grasp filename lacks timing.

**E2. Future inputs.** The predictor now opens masked features separately from scoring. We changed the unseen responses on a development sequence, then perturbed later grips at multiple cutoffs. Prefix agreement was checked in the numerical methods. The direct DEFT path also passed a short prefix check. A different set of batch companions changed its output. The [six individual replays](../results/recorded/isolated.json) quantify the full-horizon effect for one clip per configuration. The run used separate files in one workspace with a shared operator. A future blinded laboratory needs separate custody.

**E3. Attribution.** The freeze specifies the common four-member ranking and weight rule, 48 proposals, a development-only proposal bank, the number of solves, a separate start-aware learned baseline, single winners, raw-response features and structural restrictions. A cost in rollouts does not imply the same degree of expressiveness or CPU time. Releasing one physical assumption can alter which other parameters are selected.

**E4. Decision.** The [procedure](protocol.md) names all competitors, object weights, threshold logic, handling of missing rows, trigger rule and reselection within each bootstrap draw. [Tests](../tests/test_integrity.py) include a swapped winner, a dominated mean and missing entries. The public decision file records gains after reselection.

**E5. Planning.** The best predicted instant assumes a full program. Results now include a separate first-hit rule using only the current prefix. Both are camera scheduling tasks. Neither is an experiment in executed robot control.

**E6. Reference provenance.** The adapter verifies the pinned DEFT code, data and weights against the upstream Git tree, loads weights with a restricted loader and never invokes upstream training or evaluation data loaders. It does execute the verified upstream simulator. Review that code before enabling the optional reference.

## Mechanics

**M1. Mesh dependence.** A subdivided span changed a matched socket bend by 9.32 mm in the reviewer's example. The compiler now rebuilds the socket in the actual stencil and passes branch scaling and rest information to inserted nodes. The mesh remains a hypothesis. [Mechanical tests](../tests/test_mechanics.py) cover the changed stencil, damping, substeps and contact. Mesh independence has not been established.

**M2. Changed grip.** The original local law required an adjacent imposed node. The final law works at an isolated interior attachment. The trunk endpoints now define the mechanical orientation independently of which ones are grasped. This cannot measure twist or guarantee a correct attachment model.

**M3. Constitutive interpretation.** Compression can be disabled with a unilateral cord law. Quadratic vector bending, rest fields, attachment laws, bracing and refinement still come from a prescribed menu. A grip-specific rest bend can survive the bulk-material ablation. The experiment makes no claim to infer chemistry or discover arbitrary constitutive equations.

**M4. Reaction loads.** The inverse model now eliminates possible brace reactions alongside axial ones. A gravity-loaded synthetic fork with a known preload tests the distinction. Unmeasured external reactions can remain confounded.

**M5. Hypothesis weights.** Splitting the mass of one candidate between exact duplicates preserves expected value. Assigning an additional equal vote does not. The planner uses normalized weights and tests mass-preserving duplication. Fit scores and duplicate structures can change the weights. The displayed value is conditional on this menu and its error model.

**M6. Spatial contact.** Plane contact uses vertices. The sphere and self-contact routines now examine finite segments, excluding braces and adjacent self-pairs. Tests include sphere contact between endpoints and intersecting spans. The implementation samples time discretely, permits grip overrides and does not estimate impact forces.

## Vision and observation integrity

**V1. Missing data.** A shared omission could have survived pairwise comparison. The full expected roster is now required. Explicit prediction failures incur the declared penalty. Missing primary and scheduling metrics invalidate a comparison.

**V2. Moving masks.** Control changes are valid simulated interventions. The recorded benchmark demands the specified fixed mask for all frames. A test mutates a suffix to reject this leakage route.

**V3. Camera calibration.** The stereo importer checks both calibrated frame sizes and synchronization. A crop followed by resizing can still pass. The [recording protocol](capture.md) requires an independent known length, static scatter checks and unchanged cropping. A synthetic stereo fixture verifies the importer. No physical camera rig was calibrated in this study.

**V4. Generated points.** The portable start includes an observation mask. Additional mesh nodes live separately. The viewer distinguishes generated positions. The occlusion experiment reports the missing point error separately from downstream motion. Color, identity, scale and the tracked graph still rely on a controlled acquisition.

**V5. Visual evidence.** Nine schematic x–z footprints are a separate projection measure with no depth sensitivity along y. A unit test changes y while keeping the footprint fixed. No held-out photographic view synthesis or reconstruction-quality claim is made.

**V6. Linear coordinates.** Contrasts with an included mean can be reconstructed from raw responses and the mean. The matched raw basis tests conditioning, clipping and shrinkage. It guards against interpreting a regression change as new information about physics.

## Endpoint transfer review

**T1. Unequal stiffness grids.** The draft mixed two preload rules and two grasps at rates absent from its controls. Eight additional crossed restrictions now use exactly the same rate slots, prior mass and training rule. Identical slots share the forward solve. The wider grids remain as competitors. Duplicating slots changes effective regularization and cannot supply additional physical data.

**T2. Cascading failures.** A failed stationary solve originally removed a usable driven trajectory. A fault-injection test now verifies that every independent prediction survives bit-for-bit when either the stationary controls or the catenary alone fail. Unexpected programming errors stop the run.

**T3. Numerical balance.** Algebraic load balance left a question about finite integration. The [synthetic sweep](../results/simulation/held.json) compares 14 and 15 nodes, both attachment conditions and both rates over 150 held frames. Average balanced drift was 3.31 mm at four substeps and 12 sweeps, larger than the 2 mm test margin. Eight substeps and 24 sweeps lowered the mean to 0.34 mm and the peak below 0.87 mm. The final frozen transfer design uses the finer setting uniformly.

## Cross-engine decision review

**D1. Comparator tie.** A nominal tie between two actions could change the reference action through floating-point summation. The reviewer's 18-world example reproduced locally. A policy could appear to save 1.2 mm against one action and lose 1.4 mm against the other. The comparison now retains the native reference throughout, verifies the chosen branches independently before export, and rejects disagreements in the editor. A forced tie is part of the [decision tests](../tests/test_decisions.py).

**D2. Scope of the bound.** The model-prior calculation is separate from measured simulation regret. The bound applies to expected cost for mixtures retaining 90% of each prior weight, with independent per-model error intervals, one uniformly noisy comparator, a perfect reset, and no trial cost. A particular world can fare worse. An unmodeled fixture can invalidate the assumptions.

**D3. Missing forces.** The scorer now explicitly rejects nonfinite or negative contact-force magnitudes before converting them to binary contact events. The test injects a missing reading and verifies behavior exactly at the 5 mN threshold.

## A measurement before a move

The [placement planner](placement.md) was challenged with near-touching error intervals and with a rounded ruler origin that excluded the true model. Search, verification and response now share the same closed intervals, and the app gives full ruler coordinates. [Decision tests](../tests/choice.cjs) include both cases. An invalid move budget or an edited target could leave an older decision available. [Control tests](../tests/table_ui.cjs) exercise invalidation, recovery and return from a preview. The numerical audit now rejects altered witnesses and actions attached to an incompatible reading.

The camera review also found that a suggested ruler reading could fall outside the range accepted on reload. The observation selector now excludes those questions. The importer checks the affine or surveyed map, calibration ranks, weights and fitted path against the simulator. It cannot establish that the loss measurements came from the claimed photographs. New tilted-camera projects use the actual surveyed lower left as origin. Project files from the earlier convention retain their previous coordinates. Manual guidance after watching a clip remains retrospective.

## Two estimates of the same 25 recordings

The experimental reviewer recomputed warning precision and recall, inspected the influence of the two largest apparent gains and separated the archive ablation from the wider rival set. The [video diagnosis](../results/video/diagnosis.json) reports all 25 takes and the concentration of gains. The [tracked result](../results/board) also reports the lower-error fixed-law comparison outside the primary selection set. These two studies share one apparatus and one evaluation cohort. The working interface now warns about the limited sensitivity of fixture checks.

## Faint cables and the coordinate origin

Two reviewers independently challenged the [exploratory correction](../results/exploratory/field). The mechanics review prompted a check for tangential motion of the scanned point and a permutation test for simultaneous updates. The implemented ray passes through the full predicted point, and the correction is clipped after all measurements in a batch. The separate normal-only control scored slightly better on average. A 180° turn followed by a missed observation checks that the displacement rotates and decays with the basis.

The vision review distinguished a fixed two-sided contrast operation from illumination identification. It prompted crossing diagnostics on actual search lines and early and late checks on each unmeasured plug. A better fit after a translation cannot identify the source of a reference error. The [numerical tests](../tests/test_field.py) include a false anchor and the [application test](../tests/origin.cjs) verifies that the predicted camera projections remain unchanged.

## A new simulated probe test

The independent experimental review identified fractional differences from evaluating identical actions on two branches and a confounded test of advance target knowledge. Constant actions now receive the exact action cost. The comparison ignores gains up to a billionth of a millimetre when counting wins. The additional goal-blind rule optimizes the same mean task cost with a shared question. We also count how often each rival wins in the paired bootstrap. [Tests](../tests/test_touch.py) check the two response branches by direct enumeration and compare the selected values to Blood.

The mechanics review found that overwriting a simulated grip position and velocity leaves acceleration free within an integration step. The [new protocol](touch.md) measures the discrepancy with a high-inertia driven base and retains the older convention for comparison. A follow-up source review checked both the acceleration calculation and interval contact definition. The forecast also checks how often historical contact events and nominal geometric intersection disagree. The new reference can still have compliance and time integration error.

## Does the sensor beat a coin?

An independent experiment reviewer supplied a two-model counterexample for the [instrument panel](instrument.md). When the worst model depends on the move, random detector noise can beat any single fixed action. A free lottery can match that apparent improvement even if every true reading is identical. The implementation now computes the best no-measurement distribution over all moves and checks its value with a second distribution over the groups. The test must beat its lower bound after fees. The editor retains a fixed choice on a skip.

The review also identified numerical sensitivity for very large absolute coordinates, very narrow noise and high costs. Both native and browser interfaces recompute the proposed threshold's worst risk and stop on a discrepancy above a millionth of a cost unit. The [tests](../tests/test_banks.py) include complete threshold enumeration on small cases, identical readings, an interior maximum over the zero error and a lottery requiring twelve moves.

## Keeping the next experiment comparable

The previous press produced simulated penetration near both grips. The mechanics review prompted the adjacent-link screen in the [short-travel design](clearance.md). It does not screen the middle of the cable. The new study includes a separate numerical limit on sampled penetration over entire segments.

Before the new test, an independent experimental review proposed optimizing a shared reading with the option to skip after paying attention to the fee. Both the mandatory-design and skip-aware controls are included. Another finding concerned grip programs that share a start. The scorer now checks complete actions, specimen descriptions and driven coordinates. The [tests](../tests/test_clearance.py) swap two programs with identical opening poses. A retrospective comparison separately checks the best no-reading lottery if all potential outcomes for the given cable were known except for the actual support.

## Isolating a change of mounting

The mechanics reviewer of the [one-sided transfer test](sides.md) identified two confounds. Each estimator originally chose its own sensor. The first error-transfer control changed the lookup, weights and vector reflection together. A new comparison gives each estimator the identical question and cut. A second changes just the lateral residual on one side and retains the same priors, event flags and history addresses. A test also checks that the two-sided forecast keeps placement alternatives separate until after the reading.

The [development check](../scripts/rail_crosscheck.py) moves the rail in the simulator's scene file. All nine programs agreed with the reflection construction in free positions, normal reactions and contact flags on one rehearsal cable. This checks the implementation for this instrument. Its symmetry, repeatable resets, known shape family and shared simulated dynamics substantially restrict the transfer claim. A single graph with a placement parameter can represent both mountings.

## Distinguishing a sensor error from a missing support

The mechanics and experimental reviewers independently pointed out that a known starting pose can be used to read the sensor zero. The [paired study](offset-test.md) now gives a controller one measurement at reset and a second on a diagnostic movement. With the common offset large enough, the worst-case rule can tie on many single-reading choices. Further controls search all 18 single readings and all 54 paired choices separately for mean accuracy on each estimator’s own predictions.

The score table also distinguishes correct identification, multiple candidates, an empty set and a unique wrong answer. Every singleton is wrong for the withheld sphere. Numerical coverage refers to a specific simulated response and the stated envelope. The new displacements are local changes to the earlier grip programs. Neither the contact law nor the fixture family was inferred from images.

## An estimator should know when it has no measurement

The experimental reviewer found that applying the length projection a second time at the first predicted tick could alter a forecast even with an empty sensor log. The [timed receiver](delivery.md) now returns exactly the grip-only estimate at every tick without usable data. The original strict cycle remains unchanged. A direct solution of the restricted regression independently checks the nonzero prior, finite-difference transformation and added sensor variance. Tests also corrupt future arrivals and withhold each new input until the native receiver replies.

Knowing the first two poses cannot prevent later reuse of calibration footage. The scorer now offers a separate custody check for exact 25-frame matches against all eight calibration recordings. It remains possible to miss edited or noisy copies. The [missing-marker comparison](../results/exploratory/delivery) separately evaluates every single lost address against a model fitted in advance for that failure.

## Can material adaptation explain a missing fixture?

Both independent reviewers identified a shortcut in the [compression experiment](expansion.md). If we only report the sphere condition, a method that always assumes a sphere might win without sensing. The study includes a fixed central sphere, the uniform sphere mean and a reading-based choice that always presumes a sphere. All three also face two rail placements and an empty workspace. A material control now uses exactly the same rejection rule as the proposed method.

The mechanics reviewer asked whether any retuned response could explain the diagnostic reading. We check the entire line segment between nominal and stiff responses for each familiar mounting. Separately we bound the possible error of convex mixtures over the six following actions. The first calculation concerns one sensor observation. The second even allows a different mixture at every marker and instant. Neither excludes other mechanical parameters. The scorer records sphere contact and displacement relative to a paired empty workspace, including actions with no contact.

## How much could better weights fix?

The two reviewers agreed that the lower and upper tests work for fixed curves with a common shift. They raised an important limitation of the single-track and time checks. One bad recorded grip or an early tracking failure that changes later inputs can affect a whole forecast. The [diagnosis](witness.md) now states beside the result that only free reference positions may be discarded. It checks the imposed grip paths and the measured initial coordinates. A hidden starting marker is deliberately outside that check. Tests cover both cases.

An unrestricted comparison shift can conceal a large absolute offset. The tool now shows its size, the peak without the shift and the fixed blend's weights. It explains which sensor histories are outside the library. An independent numerical method using unrounded coordinates checks the result on small examples and on a real held-out motion. This assesses the optimizer. It does not establish when the inputs were recorded.
