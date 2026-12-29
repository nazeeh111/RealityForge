# Independent review before the higher-load test

An independent AI reviewer examined a fixed snapshot of the bench-study methods, protocol and tests. No higher-load signal was requested for the review. These changes precede the final freeze.

- **What does the mass do?** In the shared model, multiplying both load columns by a factor is equivalent to dividing the ridge penalty on the effective gains by its square. Six offsets can absorb constant effects. A new control sets the factor to one for both masses. A comparison can show whether scaling helps this estimator. It cannot identify suspended mass, contact force or cable mechanics.
- **Can a tare change conceal a repeated recording?** Yes. The scorer now aligns by command after commitment and measures centered force and moment differences, plus correlations of first differences, across every trial pair. It flags near copies for review and blocks a pass while retaining the scores. A synthetic circular copy with changed offsets exercises the check.
- **Can an ambiguous pair of opening angles hide a repeated command?** Yes. Only the first two angles are used for prediction. After sealing, a separate audit reports the minimum worst discrepancy over all circular shifts and the discrepancy at the operational shift. A synthetic example distinguishes the two checks.
- **What is the reference for active sensing?** A second random schedule uses the same time grid as the active selector. The random schedules are fixed draws. Any improvement concerns only the listed designs. The revised protocol specifies the windows for the final error and the 95th percentile separately.

The release provides no independent validation of calibration, load orientation or recorded clock timing. This review does not supply those measurements.

## Source-reader correction before forecasting

The [initial freeze](https://github.com/nazeeh111/RealityForge/commit/9040c6e50f02f0e63228724e91002c8c016caea0) preceded access to either higher-load file. The 10 g inputs were prepared. Preparation then failed on the 15 g file's variable name, which begins with a space. The pinned Git blob, type, dimensions and payload size matched. The identifier check ran before constructing the array. No forecast file, score or combined-file audit existed. The [interruption record](../experiments/tendon/preparation-interruption.json) lists all 33 intermediate files by digest. These are the training matrix, four command streams and 28 calibration packets.

Only the reader now trims ASCII spaces from a MATLAB **name** before the identifier and uniqueness checks. The byte, type, shape, identity and finiteness checks remain in force. The [regression test](../tests/test_tendon.py) removes this one expression in memory and recovers the original source hash. It compares the [original](../experiments/tendon/lock-initial.json) and [updated](../experiments/tendon/lock.json) manifests. All other locked files, including both protocol documents, estimator, roster, input budgets and decision code, retain their original bytes. The corrected reader is published before retrying preparation.
