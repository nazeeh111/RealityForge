# Can the ends tell us the bending direction?

**No.** An ideal freely pinned rod can bow to either side. The reflected shapes have the same boundary data and energy. Averaging them produces a line that is too short to represent the rod.

The [check](../../docs/elastica.md) uses an analytical equilibrium curve and both mirrored signs. It spans 60 prescribed combinations of length, rotation and end shortening with 15 segments. The same inputs at 31 and 39 segments test discretization. All cases are deterministic, with no held-out physical data. The source and thresholds were [fixed locally](../../experiments/elastica/lock.json) before the full grid. There was no external time seal.

| Measure | Result |
|---|---:|
| Two lower-energy solutions found by the halfway observation | 60 of 60 |
| Mean of the two correctly signed RMS errors | 0.254 mm |
| Largest signed RMS error as a fraction of length | 0.0541% |
| Fitted single cosine, with correct side | 0.394 mm |
| Cases favoring the cosine | 24 of 60 |
| Starting exactly straight without the descent check | 95.26 mm |
| Picking the wrong bend | 188.86 mm |

The signed comparison gives each method the correct side. It isolates numerical error. The new method improves the mean and the finer discretization improves the worst signed error for every input. The simpler cosine still fits better for the two smallest shortenings. In the application, resistance and socket restraint can shift or remove a minimum.

For a different decision, suppose each side is equally likely and stays fixed over the entire loading path. At the halfway point, observe one transverse coordinate with independent Gaussian noise of standard deviation 10 mm. Score mean distance over the remaining ticks and common unmeasured nodes. The expected loss is **0.321 mm** at the selected vertex and at the fixed midpoint, versus **5.93 mm** near a pin. Without a reading, half the distance between mirrored shapes gives a lower bound of 108.62 mm. Geometry already makes a central observation optimal. The proposal fails the separate gate for improving on that fixed site. These numbers are analytical expectations under idealized sensing.

Run `python3 -m scripts.check_elastica` to re-evaluate the six [decisions](checks.json) from the [180 rows](cases.csv). The [cost](cost.json) includes evaluation of the independent reference. Its 244 s wall time on a shared host greatly exceeded 5.83 CPU seconds. No material training, reconstruction from photographs or calibration was performed.
