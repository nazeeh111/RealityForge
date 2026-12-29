# Additional response study on a cable-driven bench joint

The [CD-CJME release](https://github.com/Li71226006/CD-CJME/tree/716bffceb7f72e6443b9b495a46845885bea9c7b) documents 12 runs of a single cable-driven flexible joint. The authors release only three force channels, three moment channels and the theoretical bend input. We will ask the reverse question from motion estimation. Can the nominal bend history and known suspended mass anticipate changes in sensor readings? No actual pose, tendon tension, material label or independent contact state is available for scoring.

Use filenames, author descriptions, channel order and the names of arrays as metadata. During development use only the training file (nominal 0 and 5 grams). Hold both the 10 and 15 gram recordings as test conditions. Do not request the combined file, validation file or test file in development. Freeze the full comparison, inputs, fitting and decision thresholds before reading any higher-load signals. If the split file structure differs from the documentation, resolve the training format on training only. Archive and disclose any discrepancy found at scoring. Report each complete trajectory and each condition. A repeat on one apparatus cannot increase the number of independent specimens.

The experiment concerns bench measurements. It cannot establish physical contact forces at the cable, a 3D reconstruction of this joint, a medical application or an autonomous controller. Do not redistribute source signals, equipment images, derived sessions or fitted coefficients.

## Development finding before freezing the comparison

The training file matches Git blob `afea8b084c09f34cc94a2ac9ed173a67dd98679f`, SHA-256 `3cce6a1b829ed99d9de35af596b91fe48812f2c618514a820bb5b661aa276102`. It consists of four 5,000 by 7 runs. The nominal angles in these four runs match up to integer circular shifts within 6 × 10⁻⁹ degrees. A phase-indexed replay of the training runs is therefore an essential control. Do not interpret a result as evidence of a new waveform if the other loads repeat this program. The alignment method for prediction may use only angles available by the prediction instant.
