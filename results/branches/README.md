# What one additional measurement changed

The [locked double-fork experiment](../../docs/branches.md) evaluated 249 full windows of markerless tracking estimates. It kept eight calibration windows per group, withheld 32 other windows in the same chunks and used 90 further windows for the primary comparison. The other 146 regular windows and 13 windows in a folder named for contact remain separate. The two designated leaves are measured anchor proxies. No independent gripper pose, contact, force, material identity or tracking error reference is available.

## Reading the evidence

The [paired decision](decision.json) averages over clips within each group and then weights the two groups equally. Position error averages Euclidean distances over the original degree-two markers, starting after two poses. A sensor observes just one 3D junction through the **previous** sample. All sensor candidates and both anchors are excluded from scoring in every arm.

| Primary result | Position | Distant points | 100 ms motion | Last 30 samples | Online trigger regret |
|---|---:|---:|---:|---:|---:|
| Fixed laws, mixed grips | 21.67 | 20.66 | 13.92 | 22.86 | 110.94 |
| Revised physics and hybrid regression | 21.99 | 20.90 | 13.92 | 23.33 | 111.38 |
| Fixed laws with the same sensor | 19.71 | 18.62 | 14.39 | 20.58 | 107.84 |
| Revised with selected sensor | 19.94 | 18.79 | 14.39 | 20.98 | 107.81 |
| Revised with a uniform random sensor | 20.51 | 19.79 | 14.22 | 21.57 | 108.21 |
| Revised with an unrelated residual | 23.55 | 22.26 | 14.58 | 25.44 | 109.95 |

Values are in millimetres. See the [primary means](primary.csv), [condition scores](conditions.csv) and [17,517 method-window scores](sequences.csv). The trigger stops at the first predicted hit or selects the last sample on a miss. `timing_mm` can exploit future sensor readings, so its use is strictly retrospective. Distant points exclude even the immediate neighbors of all potential sensors. The selected sites coincide with the central junction rule. The two sensor slots were 0 for rope and 1 for wire. Their indices refer to the ordered model chart.

**None of the three decisions passed.** Relative to the revised predictor with only the two drivers, the extra measurement helped position in all 37 paired chunk averages, by 2.053 mm overall (9.33% against the required 10%). The corresponding 100 ms displacement error rose 0.467 mm. The chosen sensor beat uniform placement by 0.575 mm and tied centrality. The fixed mixed control beat revision by 0.325 mm without and 0.234 mm with the extra reading. The measurement gain cannot show a structural gain. Tracker errors can be shared across markers. Chunks are not independent objects.

## One failed reconstruction

The release listed 25 markers and 23 edges for `branched_rope-2sec-006-002`. Marker 24 was isolated. As registered, the failure incurred 1,000 mm on every metric for every arm, 70 rows in total. This alone invalidates a pass. In the primary mean each of the two groups carries half the weight. One failed rope among 50 adds 10 mm to both positions and every other primary distance average before accounting for the remaining observations.

The separate [sensitivity analysis](../exploratory/recovery.json) ranks candidate spans for a single orphan using its mean distance to each closed segment in the two starting poses. It assumes that subdividing one existing span is appropriate. A hidden branch or extraneous marker could violate that assumption. If the point and both endpoints each move less than ε, each candidate distance changes by less than 2ε by convex interpolation of the endpoints. A score gap greater than 4ε therefore preserves the top rank. This is a stability guarantee about the proposed ranking alone.

The first two hypotheses, spans 0–19 and 19–20, gave 12.122 versus 10.057 mm and 12.123 versus 10.058 mm for the revised predictor without and with the extra sensor. The winning rank persists for perturbations below 4.195 mm per vertex. Excluding this clip gives 12.104 versus 10.032 mm. In a separate masking diagnostic, hiding one known interior connection at a time on the other clips produced 4,535 matches among 4,538 cases. All three errors had a stability radius below 2 mm. They share poses and material and cannot establish the missing connection. The assumed nearest span also gave worse response error with the sensor, 4.427 versus 3.959 mm. The original failure stands.

Reproduce after the full branch study in the default paths. This also writes two private sessions that can be opened separately in the lab.

```sh
python3 -m scripts.branch_repair
python3 -m scripts.check_tables
```

To try a personal case use `python3 -m forge.repair work/graph.json --out work/options.json`. Supply a JSON object containing `units` set to `m`, `start` containing two arrays of 3D points in the same order and `edges` containing zero-based integer pairs. Check connectivity independently before using any suggestion. A separate oblique view of the proposed spans or a marked sleeve can distinguish alternatives.

## Cost and traceability

The [input and forecast receipts](integrity.json) include hashes, fit losses and elapsed times. No exact 15-frame overlaps were reported among successfully prepared targets. Preparation used 8.49 CPU seconds. Calibration cost 23.85 seconds for responses and 8.64 seconds for adaptation. Shared test simulations used 365.13 seconds, readouts 38.55 seconds, sensor fusion 39.93 seconds and placement controls 4.43 seconds. These are process times, excluding the tracking pipeline, data transfer and scoring. The three-way worker runs can overlap. The experimental and [pre-freeze review](../../docs/branch-review.md) records explain the limitations.
