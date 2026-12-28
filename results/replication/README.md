# What survived a change of wire motions?

The discovery winner ranked **13 of 82** in the [reserved test](../../docs/replication.md). Its 24.07 mm mean error exceeded the fixed-tangent control's 23.06 mm. It beat that control in 6 of 18 acquisition chunks. This is a repeat on a different collection of actions. The physical wire may be the same.

| Prediction | Mean position error (mm) | Camera regret (mm) |
|---|---:|---:|
| Observed bend, both grips, drift gate (candidate) | 24.069 | 8.463 |
| Same, tangent fixed | 23.063 | 6.697 |
| Same, point grip | 29.284 | 9.080 |
| Both preload assumptions, tangent fixed, drift gate (best of the other 81) | 22.740 | 7.015 |
| Original learned transfer candidate | 30.240 | 8.537 |

Every [trial](sequences.csv) is included. The [means](means.csv) weight 44 full clips equally, totalling 6,568 measured frames before removing the two starts per clip. No exact common block of 15 frames was detected with the earlier wire group or across repeat clips. The [decision](decision.json) and [integrity record](integrity.json) expose per-chunk gains, roster, costs and receipt hashes. No inference across independent specimens is possible.

## Scorer correction

The locked scorer completed its comparisons and then failed to serialize the NumPy integer giving the rank. The first 667 bytes of the partial report (SHA-256 `5dc7e5c9240b2ec78c2eef056f7bbfcd7e8001cbd06a0d6e14bfb5d8b7020545`) matched the new report byte for byte. The original [protocol and code lock](../../scripts/replication.lock.json) remain unchanged. The [adapter](../../scripts/score_replication.py) checks the lock, runs that scorer and converts only the rank to a Python integer at write time. The [reproduction instructions](../../docs/reproduce.md#reserved-wire-actions) use the adapter.

There was no change to training, forecast bytes, roster, metrics or thresholds. The prediction manifest SHA-256 before and after scoring was `2d57fa45de2282706730b94b5c93091fd5c8cb509a30fa1c648ae8ab02937084`. The [independent summary check](../../scripts/check_tables.py) recomputes the rank and comparisons from the distributed scores. Raw overlap checks and prediction hashes require a local data run.
