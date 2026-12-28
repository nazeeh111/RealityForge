# Rechecking the endpoint result on a reserved action collection

## Status before opening the additional tracks

The [original transfer experiment](markerless.md) is complete. The proposed learned mixture lost. Among its 82 fixed choices, `cross_memory_both_gated` had the lowest average on the original rope and wire groups. These same scores cannot confirm the winner. This addendum tests that specific discovery without changing any prediction code, rates, features, penalties or training inputs.

The [new roster](../scripts/replication.roster.json) includes every raw clip under `datasets/wire/2sec` at the same [release](https://github.com/roahmlab/trackDeform3D-core-tracking/tree/d8cff606f0dda3d6453025d8bf20259039e5db15/datasets). There are 44 windows in 18 named chunks. The earlier sparse checkout excluded this directory. Before this addendum only path and blob metadata and the parent release documentation are eligible. The folder name identifies an acquisition condition. Do not infer the sequence duration from its name. Use the actual complete time axis of every window. The wire may be the **same specimen**, so no cross-specimen or independent-laboratory claim is eligible.

## Forecast

Use the locked [markerless predictor](../forge/endpoint.py) and two starting frames plus both endpoint paths through the present sample at 30 Hz. No extra motion, test pooling, filtering or refitting. Restore the same 31 linear heads from the DEFORM development fit to reproduce all comparison arms. The new candidate needs none of those learned heads. The marker immediately inside either endpoint always counts as a free observation. No newly evaluated interior position reaches a forecaster.

The selected rule uses the second pose as a rest-bend hypothesis, rates 800 and 14,000, and equal weight on pivoting and fixed-tangent boundary conditions. It subtracts simulated drift under a stationary drive, attenuated by starting speed and endpoint motion. The locked implementation repeats slots to match the earlier eight-slot comparison. The [two fixed-grip controls](../forge/endpoint.py) restrict just the attachment choice while preserving the rates, gated correction, slot count and metric projection. This is a test of retaining ambiguity over two possible constraints, not of recovering an actual rotational joint.

## Decision

Run all 82 arms. Average each full-suffix free-marker position loss equally across the 44 windows. Choose the better single-attachment baseline on this mean from `cross_memory_pin_gated` and `cross_memory_clamp_gated`, with the first winning a tie. The candidate must lower its error by **at least 2 mm and 10%**, win in a majority of equally counted chunks against that same single baseline, increase mean offline camera regret by at most 2 mm, and finish within 2 mm of the strongest of the other 81 forecasts on position. All conditions are necessary. Report full ranks, per-chunk paired differences and both grip controls. Preserve the 1,000 mm penalties for invalid forecasts and paired scheduling failures. Missing rows invalidate the decision. This is descriptive across one acquisition group, with no population interval from dependent windows.

Fingerprint all overlapping 15-sample blocks in the new set and compare them to the original 4sec wire group using the raw ordered coordinates. Count exact matches with earlier new windows too. Any exact overlap with the discovery collection invalidates a pass. Different viewpoints, warps or filtered duplicates need not be exact. Checkpoints, controls and raw responses stay separate. Store only hashes and numerical outcomes publicly.

## Reproduction

First run the [endpoint transfer](markerless.md) at least through its training stage. The new preparation adds the reserved path to the existing local sparse checkout under `work/`. The following calls use an independent run directory, with the same numeric thread settings as before.

```sh
python3 -m scripts.replication prepare
python3 -m scripts.replication predict --jobs 3
python3 -m scripts.replication score
```
