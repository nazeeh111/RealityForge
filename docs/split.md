# Data partition before model development

Source revisions are pinned by the acquisition code. Only training clips from DEFORM DLO1 and DLO4 and DEFT BDLO2 and BDLO4 may be inspected during development. Development scoring may hold out other train clips of these objects. No other object's tracks, no eval clips or middle-grasp recordings may inform method development. Published topology, marker order, data layout, coordinate systems, file names and grip indices are metadata. Files may be downloaded intact and hashed before the freeze.

The test objects are DLO2, DLO3, DLO5, BDLO1, BDLO3, BDLO5 and BDLO6. Include all end-grasp eval sequences on those objects and both available changes of grip (BDLO1, BDLO3). Adapt using end-grasp training clips only. Test the full remaining sequence open loop after two observations, with prescribed grip markers as the only new observations. Do not count a prescribed marker in the score. Group uncertainty by object. The method, adaptation budgets, metrics, and decision thresholds will be committed before any test runs.

Public metadata and published scores are known. This is an internal holdout on public data, with no independent custodian. Adjacent captures may be correlated. The upstream projects do not establish independent manufacturing batches or independent laboratories.
