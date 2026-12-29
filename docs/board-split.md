# An independent planar recording release

The [upstream source](https://github.com/ludwigstr/World-Models-for-DLO/tree/b9456f87c7f29a2e04f50f1a5e57fcd3bbaaee37) describes four cable tracks with 16 two-dimensional points each and 36 recordings. The task is prediction of projected deformation given boundary motion. Treat one complete recording, including **all four** cables, as one trial. Do not infer four independent objects. Metric scale, grip and time semantics must be checked against the published methodology. No claim of 3D reconstruction or observed contact follows from a projected curve.

Use only repository metadata, documentation and implementation files to make the [split](../experiments/board/inventory.json). Pin all 36 matched names and Git object IDs before fetching any actual recordings or inspecting per-trial scores. Sort the date and time strings in increasing order.

| Role | Named date | Complete recordings | Permitted use |
|---|---|---:|---|
| Calibration | 21 October | First 8 | Estimation, tuning on whole calibration clips, decoder and pilot checks |
| Development | 21 October | Next 3 | Design choices only, no final fitted coefficients |
| Further same date | 21 October | Remaining 16 | Unseen motion evaluation |
| Later dates | 26 and 28 October | 3 and 6 | Unseen motion evaluation across dates |

Reserve the last 25 recordings and corresponding videos until a second freeze of the protocol, algorithms, scoring and success criteria is verified on GitHub. The earliest evaluation ID is `20261021_170550`. Check for reused windows at preparation. The filename gaps do not establish separate experimental resets, distinct physical samples or independent errors. Report all three dates, distinguish the later recordings and avoid population inference. Never access fitted upstream models, per-clip scores, or overlays during this comparison. The release's README indicates that several supplied fits used all clips. That disqualifies the fits as held-out controls.

Check public availability of recordings and the correspondence of video and tracks first on development data. If they cannot be paired, document the failure and do not present a video as a synchronized measurement. Keep footage, tracks, imported code, fits and simulator exports local. No general license was evident in the top-level release or its data tree. The license in a nested simulator directory applies separately. Only original methods, hashes and numerical summaries from this work belong in this repository.
