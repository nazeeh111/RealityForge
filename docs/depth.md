# One rope from aligned depth, then a simulated move

## Input and physical limits

This importer accepts one complete, slender, unbranched rope with no crossing or occlusion in its binary mask. Use a rectified pinhole camera with optical z depth, x right and y down. Supply three aligned files for each pose.

| File | Meaning |
|---|---|
| `depth.npy` | Height by width uncompressed NumPy array of distances along the optical axis. Set the scale explicitly. Zeros and nonfinite readings are invalid. |
| `intrinsics.npy` | Single 3 × 3 pinhole matrix with positive focal lengths in pixels and a principal point inside the image. One leading singleton dimension is permitted. |
| `mask.png` | Grayscale mask of the same dimensions. Nonzero values 1 or 255 indicate the cable. No clipped edges. |

A silhouette alone cannot establish hidden topology, endpoint identity or material properties. The assumed circular section, camera intrinsics, registered depth, velocities, gravity direction, simulated supports and imposed grips are distinct from measured depth. By default a nearby dominant plane supplies an estimated up direction. We orient its normal toward the camera and **assume it is horizontal**. It may be a wall or an unrelated surface. We apply no contact force from that plane. Set `--up X Y Z` to supply a calibrated camera-frame direction instead. The two reconstructed starting poses repeat one frame. The velocity is assumed zero. The first and last pairs of landmarks are **virtual anchors** on the inferred shape. They do not identify any actual gripper.

## Import and use

From the checkout with NumPy, Pillow and the compiled solver, place each triplet in a local folder. For depth stored in millimetres and a second independently captured goal use

```sh
make
python3 -m pip install Pillow
python3 -m forge.depth_lab work/pose --scale 0.001 --out work/pose.world.json
python3 -m forge.depth_lab work/pose --scale 0.001 --target work/goal \
    --out work/reach.world.json
```

For depth already in metres choose `--scale 1`. The output uses metres. Open either JSON in the standalone editor. Select an individual mechanical hypothesis to see its forecast. Inspect the fit statistics, units and gravity axis before relying on any distance. Change the bend response, constraints, motion, table height or gravity. There is no recorded motion associated with a static target. All subsequent responses, including successful-looking placements, are simulated. Do not send these paths to hardware. Use the [validation protocol](validation.md) for physical tests.

The default `--geometry axis` attempts to correct for seeing only the surface. `--geometry surface` puts the axis directly on the measured surface. `--geometry ray_shift` shifts by a radius along each viewing ray. `--geometry recentered` uses the proposed lateral recentering, smoothing and local orientation but applies a constant radius offset along the projected viewing direction. All four generate candidate centerlines. For measured motion across multiple frames use [persistent landmark tracks](capture.md). Independent single-frame fits can reverse point order and should not be treated as tracks.

## Geometry check frozen before opening the second view

The [PhysTwin-MPC release](https://github.com/Jianghanxiao/PhysTwin-MPC/tree/2f1ce730b51b7ea873b68d5e13e45ba304220641) includes a [source](https://github.com/Jianghanxiao/PhysTwin-MPC/tree/2f1ce730b51b7ea873b68d5e13e45ba304220641/source_rope) and [target](https://github.com/Jianghanxiao/PhysTwin-MPC/tree/2f1ce730b51b7ea873b68d5e13e45ba304220641/target_rope) snapshot. Its [conversion code](https://github.com/Jianghanxiao/PhysTwin-MPC/blob/2f1ce730b51b7ea873b68d5e13e45ba304220641/segment_to_pcd.py) describes depth in millimetres and the pinhole coordinates. No separate license was verified for this release. The adapter obtains just the two input triplets in a local Git checkout and verifies their blob IDs. No external program or pickle is loaded. We do not redistribute those files or their reconstructed worlds.

The target snapshot informed development, including inspection of its mask, overall depth statistics, and experimental residuals. We also used a generated cylinder with known ray intersections. Before decoding the **source** triplet, fix the algorithm, loss and thresholds in Git with [a separate lock](../scripts/depth.lock.json). The source check tests a second static pose of potentially the same object. One camera and two images give no evidence about independent devices or motion. The release names indicate an intended start and goal. The path between them is unobserved.

1. Assume the complete mask and intrinsics are given. For each foreground pixel with column u and row v, withhold depth when `(u+2v) mod 5 = 0`. No held-out depth enters fitting, including scale, radius, plane or point order. The same mask is used for geometry and visual evaluation. Adjacent readings share errors. This is a spatial interpolation and consistency check.
2. Compute 8-connected foreground path distances from two opposite extreme pixels. Form a coordinate from the difference and refine three times by projecting onto a smoothed median path. Extend the end tangents to limit skew from terminal corners. Fit per-section surfaces to the remaining valid depths. Obtain a common radius from the median of section widths between lateral 5th and 95th percentiles divided by 1.8.
3. Iterate the tangent estimate three times. For each section compute the unit projection of the viewing ray perpendicular to its tangent. For a circular tube of radius r and lateral offset q, use `sqrt(max(0,r²−q²))` as the displacement from the visible point toward the axis along that projected direction. Take a robust median across the section, smooth and resample to 19 model points. Compare with all three alternatives above using the identical radius.
4. For every valid hidden pixel evaluate the absolute difference between the 3D distance to the closest reconstructed segment and the estimated radius. Require at least 100 valid samples. Report the count, mean, median and 90th percentile of errors in mm for each method. Separately compute intersection over union between the given mask and camera rays intersecting the modeled tube by tiling the image bounds enclosing the projected tube. Also score the first visible ray intersection. Report hits, misses and median absolute depth discrepancy among hits. Cap each absolute depth discrepancy at one diameter and charge misses that diameter when computing the mean capped loss. Mask overlap is in-sample. It cannot establish the unseen side or a correct centerline.
5. For a descriptive pass require median error at least **0.5 mm and 10% lower** than the strongest control on median error, 90th percentile and mean capped visible-depth loss no larger than that control, and overlap no more than 0.02 below the best control overlap. Failure to reconstruct invalidates a pass. Do not tune on this result. Degenerate silhouettes, multiple components, unreliable scale and ambiguous background are reasons to report a failed case. The numerical rules are in [the importer](../forge/depth.py). Write the source-only decision to `geometry.json` before processing the goal. See the [pre-freeze vision checks](depth-review.md).

## A separate design exercise

Orient both inferred curves lower end first and translate the target so their lower endpoints coincide. No length rescaling, orientation optimization or physical correspondence verification is performed. Assume common horizontal axes. Equal fractional arclength does not establish material identity. The lower pair stays fixed. The upper pair translates through two smooth waypoints, with a radial displacement cap of 34% of inferred length or 150 mm, whichever is smaller. Project each offset to respect a bound on the internal chord. No acceleration, collision or force feasibility is guaranteed.

Simulate 91 samples at 60 Hz with four substeps and fifteen sweeps. Charge the mean distance to the goal over the last ten frames and all free nodes. Minimize the largest loss over four material and grip hypotheses. Begin with a hold and direct translation toward the target tip. Compare six axis perturbations at each of two waypoints and four decreasing step sizes. This is a bounded pattern search. Improvement on its own simulation objective is expected by construction and cannot validate physical placement. The method does not run the authors' robot controller. Replay the selected move in each of the four hypotheses. Report original and translated clearance estimates relative to the inferred planes, absolute and relative length mismatch, worst predicted stretch and compression, errors at imposed anchors and their final distance to the goal. Negative clearance means the inferred tube would penetrate the hypothetical plane. Positive clearance does not prove the absence of a support.

## Reproduce on the two public snapshots

After reviewing upstream terms, use a clean checkout and choose a new output folder. Only hashes and numerical results may be published. Preserve the local files for private review.

```sh
python3 -m scripts.rope_depth --run work/rope-depth
python3 -m forge.lab replay work/rope-depth/reach.world.json --out work/rope-motion.csv
```
