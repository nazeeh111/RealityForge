# Cable experiment

Can an operator tell when a change to the model helps predict a cable's motion? Start with a measured trial. Keep the grip paths, free markers and candidate runs distinguishable in the viewport and timeline. The operator should be able to see where a prediction fails, compare another explanation, simulate a different action, and decide what measurement would change a choice.

- Handle chains and trees with a labelled sequence of landmarks along each branch.
- Read optically tracked positions in metres, z up, at 100 Hz for motion capture and 30 Hz for the raw markerless studies.
- Mark grips individually. Their trajectories supply boundary conditions, never targets.
- Distinguish geometry inferred from samples from the unmeasured surface between them.
- Show the frame, elapsed time and physical error in millimetres together.
- Let an experimentalist orbit the harness, select a landmark and edit a grip or material.
- Keep a recorded-action error trace separate from a simulated intervention.
- Capture the next trial with the same labels and update competing explanations.
- Carry units, evidence and limits into portable exports.
- Offer a small local simulation when no recordings have been fetched.

The framed sheet (seed 1411928021) keeps controls near the replay in a long session. The frame takes its tint from a grey-green metrology bench. A forked cable is the mark. The predicted centerline, motion-capture beads and discrepancy vectors share one 3D coordinate system and time cursor. A localized error should lead to an editable constraint. No invented measurement or force readout.

## Interface checks

The desktop layout separates scene layers, the time-linked 3D view and the selected inspector. Narrow layouts collapse the layers behind a button and place controls below the stage. World coordinates feed a perspective renderer with depth ordering, view presets and a local scale bar. Use a named landmark and keyboard rotation as alternatives to pointer picking. The score always excludes the input prefix and prescribed grips. A changed motion or environment replaces the recorded comparison with a displacement trace.

The renderer was exercised on offscreen drawing surfaces at 880, 680 and 376 pixels wide in three views with synthetic, motion-capture, tracked and inferred depth sessions. Inferred tube points have small rings in place of beads. Static goals in amber and a feasible fit to the relaxed geometry in violet can be distinguished even in the narrow view. Browser-level layout and pointer operation remain unverified in the development environment. Numerical controls, portable assets and decision policies have separate JavaScript checks. The binding test supplies inert element objects to exercise control flow across file changes, four panels, edits, undo the one-frame sensor, the shape search, the static overlay witness export and a separate rotating log. On scan playback a violet ring appears at the previous observation. The timing panel disables advance scheduling while an estimator needs future readings. It cannot test native dialogs, browser behavior or final CSS geometry. The design lint found no hard errors. Retained warnings concern monospaced measurements, slider and overlay shadows, scene shading, byte padding in a file digest and a numerical variable named `robust`.
