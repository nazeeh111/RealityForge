# Why a better grip check can hide a bad contact

**The high simulated reactions survive a much smaller time step.** We repeated the entire plane experiment on four virtual cables after seeing the [original failures](../../touch). The two largest acceleration discrepancies occurred on cases 009 and 012. Case 021 had the largest distal error. Case 000 provides a reference. This selection is deliberate. There is no population estimate here.

Each of [36 configurations](sensitivity.csv) includes all nine programs of that cable. Each setting below shows the peak total support-normal force over integration steps and the maximum penetration of the cable surface below the plane at the 100 Hz output frames. A positive depth is geometric overlap in the compliant simulator. Nothing in this table is a physical force measurement.

| Change from 20 substeps per 10 ms | 009 peak (N) | Depth (mm) | 012 peak (N) | Depth (mm) |
|---|---:|---:|---:|---:|
| Original | 271.70 | 7.139 | 117.17 | 1.562 |
| 40 substeps | 272.92 | 7.173 | 117.16 | 1.576 |
| 80 substeps | 271.62 | 7.135 | 117.99 | 1.583 |
| 160 substeps | 272.41 | 7.159 | 118.49 | 1.590 |
| Ten times the artificial base inertia | 272.03 | 7.150 | 115.93 | 1.559 |
| Half the sliding friction | 190.84 | 5.062 | 19.35 | 0.296 |

All peaks for these two cables occurred during the diagnostic press. Increasing the numerical inertia from 10,000 to 100,000 kg reduced the maximum acceleration discrepancy from 0.01075 and 0.01138 m/s² to 0.00107 and 0.00114. This would clear the 0.01 limit while leaving the severe reactions. A more closely tracked drive can still push an unrealistic reference into a support.

Halving sliding friction changed free positions by 6.167 and 2.964 mm on the press, averaged over markers and time, and by 1.339 and 1.127 mm across the six evaluation motions. On both cables every binary evaluation event stayed the same. A 5 mN presence flag discards almost all the information in a large reaction. Friction sensitivity is consistent with constrained sliding, but does not uniquely identify a wedged link. Discretization error, the imposed grip and the compliance model remain relevant. We retained the original trajectories and failed checks. The subsequent [shorter-motion design](../../clearance) has its own independent cohort.

## Recheck

Complete the [paired simulation](../../../docs/touch.md) locally first. Keep the same compiled driver. Use `python3 -m scripts.drive_audit --jobs 2` to compile the two additional inertia settings and regenerate the table under `work/press-audit`. An interrupted job can reuse unchanged, completed receipts with `--resume`. The audit checks the original runs against the reference positions, forces and endpoint errors. Run `python3 -m scripts.check_tables` to check the published grid, baseline values and diagnostics without MuJoCo.

The table records maximum discrepancy in base acceleration, distal tracking error, mean and peak free-point change from the original, and the fraction of changed contact flags over six evaluation actions. The maximum position change includes the three diagnostic actions. The completed calculations used 3.27 parent and 312.39 child CPU seconds, excluding compilation and earlier attempts. A first pass printed 36 peaks but stopped during temporary-directory cleanup. All 36 reproduced exactly. A restart of the check preserved 33 completed receipts. No configuration was discarded.
