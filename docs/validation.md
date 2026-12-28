# Prospective validation at another laboratory

This protocol proposes a **new acquisition**. The public studies are retrospective. The synthetic support study supplies hypotheses for a physical experiment. A laboratory can run the anonymous handoff with the command-line tools in this repository.

## 1. State the decision before acquiring outcomes

Choose and register one of the following questions as primary. Analyze the other separately if resources permit.

- **Conditional motion.** Given two initial 3D poses and the realized boundary trajectory through the current frame, how accurately does a method predict free movement? The packaged commands implement this test. The realized boundary can contain information about the response.
- **Command response.** Given initial poses and a controller program, how well does the method anticipate outcomes before the action occurs? Commit predictions before executing actions. Boundary tracking error, actuator compliance, latency and slip now count toward error. The packaged measured-grip handoff does **not** establish this claim.

Register the commit hash, compiler and package versions, a dated copy of this document, specimen and action roster, calibrated rig, rejection policy, stationary noise, priors, costs, contact thresholds, baseline definitions, primary analysis, stop date and intervention limits. Publish a registration digest with a neutral custodian. Prevent changes to methods and model-selection criteria between registration and reveal. Use an isolated predictor environment. Code hashes detect mismatched files under an honest execution protocol. They cannot enforce custody.

## 2. Use independent specimens and a common capture design

An example confirmatory design uses 24 independently acquired test specimens, twelve straight and twelve branching, in addition to separately sourced pilots. This is a proposed operational design, without a power guarantee. Choose the final number using pilot variation in paired **specimen means**, an acceptable detectable effect and expected attrition. Freeze that number before test collection. Keep pieces from the same spool or manufacture lot in the same allocation block. If only a few lots exist, report lot-level uncertainty and describe dependence. Do not turn video windows into independent samples.

Measure unloaded centerline length, diameter, mass, fixture offsets and ambient conditions with separate instruments. Keep these measurements with the custodian for stratification unless each method receives exactly the same declared information. Record any weights, clips or optical markers added to the cable. Sample varying stiffness, mass distribution and curvature without exceeding the laboratory's fixture limits. A held-out material requires independent labels or a physical test of a sample, not a model's stiffness estimate.

Use the [capture guide](capture.md). Assign a fixed ordered trunk, degree and branch roots. Track each point once, including junctions. Use 500 samples per take, at 100 Hz, with two stationary exposures before motion. For a direct reproduction, hold both pairs of trunk endpoints for the base layout and impose a single interior trunk point and the far pair in the changed layout. Freeze the interior point by topology before collection. Preserve the designated scheduling marker as a free point. If a hand can slip, measure the boundary and tag a separate slip event. Archive any change in grip identity within a trial for a distinct changing-mask analysis.

**Quality gates for this proposed trial** should be validated on pilots. A starting template is a synchronization error below 1 ms, 95th-percentile stationary 3D scatter below 2 mm and absolute error below 2 mm on a calibrated reference distance at near, center and far positions. Keep full images, raw detections, exposure, rectification maps, intrinsics, extrinsics, units and timestamps. Use a moving calibration bar for time offset. Reject silent marker swaps, clipped views or gaps before exposing outcomes to the model team. Record the rejected trial and reason. Do not smooth through the prediction boundary, even when estimating the starting velocity. If the apparatus needs broader tolerances, update the registration **before** test acquisition and report the deviation.

## 3. Separate calibration, interventions and controls

Assign eight independent calibration takes per object to a fixed end-grasp layout, six for fitting and two for selection. Use low-amplitude translations, differential pulls and slow oscillations at several directions and rates in the approved workspace. The test starts from independent resets. Reserve, for example, four full motions combining new speed profiles and directions at the original grasp and four under a different attachment layout. Include at least one quiet hold and one action expected to expose each hypothesized support. Keep any actual obstacle trials separate from the free-space ranking.

Use a reproducible randomization seed deposited with the custodian. Randomize intervention order within reset blocks and record hysteresis, temperature, recovery time and actuator tracking. Pair every alternative action on the same specimen and starting jig. Define tolerances for pose, residual speed and grip error from pilot repeatability. A control replay before and after a block can identify irreversible change. Preserve both as controls. If a reset fails, keep the event in the denominator and document whether the trial was safely completed. Follow the site's approved process for load limits, guards and stopping. Software move proposals and generated probe plans are never machine commands.

For active identification, compare no probe, random measurement, high-disagreement measurement, maximum expected loss reduction and the uncertainty-protected policy. Give each one-probe policy the same reset, measurement precision, time, allowed displacement and action menu. Precommit the threshold, measurement axis, time, allowed sensor error, two moves and fallback. Log probe duration and the number of resets. Execute each follow-up from a separate reset. Observe a full menu under balanced assignment or use a randomized policy comparison. Claim per-trial oracle regret only where counterfactual costs have actually been measured. A paired sample across repeats remains subject to reset noise. Never substitute predicted alternative outcomes for real ones.

## 4. Anonymous, auditable handoff

Use distinct machines or isolated accounts for the custodian, predictor and evaluator. Keep every packet and log private. Obtain permission before sharing any tracks. The custodian runs the example commands below from a checkout where `make` has succeeded. Replace take names with the eight preassigned files. Use fresh directories per episode. Printed digests should be logged independently with a trusted timestamp.

```sh
python3 -m forge.prospective pack \
  --calibrate work/cal-0.json work/cal-1.json work/cal-2.json work/cal-3.json \
              work/cal-4.json work/cal-5.json work/cal-6.json work/cal-7.json \
  --test work/reserved.json \
  --private work/custodian/receipt.json --blind work/send/trial.json
```

Send only the anonymous input and its separately recorded SHA-256 to the prediction operator. The packet includes complete anonymous calibration examples and the two measured starts plus the imposed time series of this trial. All future free points in the driver tensor are zero. Calibration labels and source descriptions are stripped. A 25-frame exact collision with calibration is rejected. The operator should be confined to the registered code, numerical environment and that input. The command can be repeated on an independent machine.

```sh
python3 -m forge.prospective predict --input work/send/trial.json \
  --input-hash "$INPUT_SHA" --out work/return/forecast.json
```

The operator sends the forecast and its externally timestamped SHA-256. This run includes transport, projected delay regression and three physical families with their best, weighted and corrected outputs. It is a **fixed 11-method prospective subset**. Register any additional upstream or neural arms independently. Do not claim a comparison with omitted methods. The script is a replayable convenience. An external custodian should run future-command perturbation tests, inspect the allowed input schema and enforce the chronological interface. An entire grip path exists on disk for reproducibility.

Before scoring, obtain commitments for every registered method and trial. A missing file remains a failure. The custodian supplies the retained receipt digest and forecast digest through a channel independent of the data files. The private overlay is optional.

```sh
python3 -m forge.prospective judge --input work/send/trial.json \
  --private work/custodian/receipt.json --private-hash "$RECEIPT_SHA" \
  --test work/reserved.json \
  --forecast work/return/forecast.json --forecast-hash "$FORECAST_SHA" \
  --out work/custodian/score.json --overlay work/custodian/replay.json
```

A separate contact record can be bound using `--contact work/contact.csv` in **both** custodian commands. Its header is `frame,contact` and it must contain exactly 500 consecutively numbered rows from 0 with values 0 or 1. Missing values invalidate that record. The free-space subset records the count only. Use the separately registered support hypotheses and event predictions for scored contact comparisons. Each input, output and original target remains distinguishable. A changed file is a reason to investigate, never to silently regenerate a commitment.

## 5. Define the evidence that could change a conclusion

For the 11-arm test, average free-point 3D position error over frames 2–499 and then over complete motions **within** each specimen. Compare the projected revised hybrid with the best fixed-family, transport or delay arm on the end-grasp subset. Exclude other revised outputs from comparator selection. Require reduction of at least 10% and 2 mm, positive wins on at least two thirds of specimens, a positive lower endpoint of a paired 95% bootstrap interval and no more than 2 mm increase in average scheduled-trigger regret. Draw 10,000 samples with seed 20261227, reselecting the best comparator within each draw. Block on independent specimen or lot as registered. Every unrecoverable reconstruction or prediction failure carries 1,000 mm primary and trigger loss. Distinguish acquisition failures that make an observation unavailable for every arm and give sensitivity bounds for them. Record all failures, exclusions and totals before unblinding.

Publish the new-grasp, out-of-distribution, and support conditions separately. Compare segment-vector and length errors, 100 ms displacement, drift by horizon, angular response near the driven boundary, worst motions and missed crossings. Give measured outcomes for the camera decision, its online counterpart and any real placements. Report calibration, training, prediction, compute, labor, energy if measured and intervention costs separately. Publish independent object estimates and uncertainty. If reporting uncertainty coverage, fit the radius on an independent calibration partition and check object-stratified coverage, sharpness and abstention. Keep schematic rendering, held-out camera reprojection, occlusion-conditioned accuracy and physical metrics separate.

For actual contact use a synchronized, independent transducer or annotated side view. Deposit the unloaded noise distribution, threshold, hysteresis, timestamp error, detection bandwidth and annotation agreement before evaluation. Count contact confusion at the common sampling rate and report events, missed onsets and onset error among paired events. A geometric crossing or predicted constraint activation alone is not an observed collision. Use measured force or slip metrics only when the instrument provides them. For novel object identity, compare factory properties only with independent measurements. For generated hidden geometry, separately test held-out camera views or controlled reveals.

Publish the analysis code, inventories, exclusions, deviations, registration, receipt hashes, apparatus diagram, calibration checks and all permitted aggregate results. Do not publish unlicensed recordings, private device details or identifiable participants. A result is a prospective replication only after independent physical data have been collected, predictions sealed and outcomes scored.

## 6. Optional independent measurement track

The [interleaved sensor](cycle.md) makes a stronger custody separation possible. Predeclare the ordered tree, sample period, materials, calibration budget, four grips, instrument precision, maximum clock skew, data bandwidth and the exact points reserved for scoring. The common score must remove every possible sensor address. Measure physical loss and latency for each instrument configuration. Sampling different markers on a previously fitted track tests a software channel only.

1. Supply an initial pair of poses and anonymous calibration takes to the estimator. Create and commit the C++ receiver model with `forge.stream init`. Record its digest and the measurement order before beginning the test motion. For the four-grip control omit all additional readings. For the static sensor controls, lock the one selected address using calibration alone or evaluate each address independently. If instrument configuration can alter the dynamics, randomize assignment and repeat from reset.
2. Send only the current four grip positions and the addressed previous observation at each step. Hold the next input until this output is committed in an independent log. If real acquisition cannot pause, use an isolated acquisition buffer with monotonic timestamps and release packets in order. Measure end-to-end time separately. Record every missed deadline, wrong address and rejected packet. Stop and mark an incomplete prediction on missing samples under the current estimator. Predeclare any future interpolation policy separately.
3. On a separate clock and camera system, record the unsensed point tracks and a synchronization event. Calibrate inter-camera registration without the scored motion. Confirm measurement identity by observing reference markers at reset. Retain the original timestamped readings from each system. Assess whether occlusion, marker mass or electronic switching introduces bias.
4. Compare against reference coordinates **at the prediction timestamp**, never against the delayed observation as if it were current. Report displacement errors at 100 ms, position, segment vectors, delayed estimates, failure rates and online trigger decisions. The registered hindsight static comparisons are descriptive bounds on the listed policies. Their site selection requires test outcomes. Use a calibration-chosen policy for any deployed action.
