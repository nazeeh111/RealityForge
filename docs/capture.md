# Measure a cable

Use synchronized landmark tracks from a motion-capture system or a **rectified** stereo pair. A bare phone video cannot provide scale, hidden depth or intrinsic stiffness here. The stereo option assumes two pinhole views with equal intrinsics, known horizontal baseline, square pixels and negligible residual distortion. Mount the cameras level or rotate the points into a gravity-aligned frame in your own calibrated tracker. A camera pointing down breaks this gravity convention.

## Record

1. Give every observed point a stable ID. Number the trunk first. List each branch from its existing attachment to new points. Measure the marker spacing on a ruler. For the public studies the first and last pair of trunk markers follow two grips. Measure the paths even if you commanded a nominal motion.
2. Keep the sample interval constant, ideally 100 Hz. Collect at least two frames before motion. Capture the same layout for at least three separate calibration motions and one untouched test motion. Eight calibration clips reproduce the study budget. Move within your fixture's established range. Keep motion small and reversible. This is a simulation aid with no robot interface.
3. Use a separate sync pulse, a known distance in the workspace, and a stationary hold. Check the actual reconstructed distance and triangulation scatter before accepting a take. Recalibrate or reacquire if colors cross, markers disappear, or synchronization drifts. Added markers can change the dynamics. Document them.
4. Archive raw observations and commanded trajectories separately. A grip track may include unmodeled compliance. No load cell is assumed. Scale and stiffness cannot both be inferred from uncalibrated image motion.

## Local import

A configuration names the object, chains and imposed marker indices. In this example marker 5 branches from 2. A single-cable five-marker capture would omit the second chain.

```json
{"label":"Fork A","chains":[[0,1,2,3,4],[2,5]],"grips":[0,1,3,4]}
```

Each metric CSV row is one frame. Coordinates are metres with z up. Times are seconds. Use the exact header in numeric ID order.

```text
time_s,0.x,0.y,0.z,1.x,1.y,1.z,2.x,2.y,2.z,3.x,3.y,3.z,4.x,4.y,4.z,5.x,5.y,5.z
```

In the standalone lab choose **Open → Open a local file** and select the CSV. Choose metres or millimetres. Enter `0,1,2,3,4` on the first line and `2,5` on the second for this example. Enter `0,1,3,4` for **Imposed point IDs**. Opening the reconstruction uses only two full poses plus the imposed paths for the simulation. All other positions remain available for synchronized comparison. A scale error can produce plausible motion and invalidate the scores. Check a known distance independently.

A single ordered chain of at least five markers sampled at 30 Hz with both endpoint IDs imposed in ascending order uses the [two-attachment model](replication.md). Its tangent hypothesis translates each inner neighbor along with its endpoint. The neighbors are still scored. This model placed 13th on the reserved wire actions. A good score on one collection does not ensure the same ranking on a new cable. Other CSV layouts use uncalibrated presets. For a matched Python replay of that endpoint model, convert the CSV to a metric capture, then run `python3 -m forge.endpoint_lab --capture take.json --out comparison.json` on at least seven frames.

The Python converter expects metres. For the fork above use

```sh
python3 -m forge.capture fork.json take.csv --out take.json
```

For two views, add a rig to the configuration. Replace the example values with your calibration. Use one CSV per camera with columns `time_s,0.u,0.v,1.u,1.v,...` in pixels. Start both clocks on the same event. Keep both rectified frames uncropped at the calibrated dimensions, without stabilization, zoom or resizing. Matching dimensions alone cannot detect a crop followed by rescaling. The left image should see the point at a larger horizontal coordinate. The converter reports a first-order depth noise estimate under the supplied independent pixel uncertainty. It does not account for calibration bias.

```json
{"label":"Cord B","chains":[[0,1,2,3,4]],"grips":[0,1,3,4],
 "rig":{"focal_px":960,"baseline_m":0.16,"cx":640,"cy":360,"width_px":1280,"height_px":720,"pixel_sigma":0.5}}
```

```sh
python3 -m forge.capture rig.json left.csv --right right.csv --out take.json
```

For a pair of recorded PNG sequences install Pillow. Use a folder for each camera, each containing `times.csv` with header `time_s,file` and local PNG basenames. Add a `markers` field to the rig configuration. Calibrate one RGB triplet per point in ID order. Use distinct colors in stable lighting against a contrasting background. Each match must be one connected component with at least four pixels. This deliberately simple detector rejects ambiguous frames. A single wrong but plausible match can still pass. Review both views and link lengths.

```json
{"colors":[[255,50,50],[50,220,60],[40,70,250],[240,220,50],[240,60,230]],
 "tolerance":35,"diameter":28}
```

```sh
python3 -m forge.capture rig-with-markers.json left_frames --right right_frames --out take.json
```

The stereo output origin is the left optical center, x right, y forward and z up. The default gate permits at most 1.5 pixels of vertical disagreement and requires at least four pixels of disparity. The importer rejects gaps, timestamps more than 0.1 frame apart, wrong dimensions and non-finite positions. It never fills a free marker from future data. A quality warning above 15% link variation warrants checking identities, marker slip, actual stretch and scale.

Generated midpoints, synthesized poses and conditional completions are hypotheses. The tracked positions remain distinct from rest lengths, bending parameters, assumed radii and simulated obstacles. Keep your recordings local and obtain authority before sharing them.
