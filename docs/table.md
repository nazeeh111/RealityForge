# From a movie to an editable cable

Save [CableTable.html](https://raw.githubusercontent.com/nazeeh111/RealityForge/main/CableTable.html) and open the saved file in a recent browser with WebAssembly and Canvas 2D. The example, curve search, tracker, numerical solvers and fonts are embedded. Nothing needs an account. Your browser must support the codec of any local movie you open. The optional Python workflows below use FFmpeg.

## Try it in a minute

1. Select **Try symmetric compression**. A 600 mm straight cable shortens by 120 mm and then relaxes. The same grip motion admits two very different bends.
2. Select **Jump to…** in the bending panel. The ruler joins the places where an extra observation would most clearly distinguish the two solutions on this supplied motion. In the built-in example the separation is about **298 mm**. Select **Original solver** to see the straight stationary solution. Select **Prefer left** or **Prefer right** to descend in either direction when two alternatives are found.
3. Select **Trace video → Try practice pattern → Open in lab**. This procedural animation is an input test. No underlying coordinates are given to the reader. Try **Find one useful reading**. Click where the dark cable crosses the violet ruler. Use **Compare change** to see the largest difference on the remaining path. The offset can disagree with all the proposed models.
4. In **Table**, drag the end marked 15 or use **Change action**. Try changing the restraint and the retained bend. Export a **Simulation model**, open it again and compare the response. A new move has no recording, so its display omits the original error and camera overlay.

![Simulated opposing bends with the same end positions. Their separation is 298 mm at A8.](bending.png)

*Direct rendering from the demonstration. Teal follows one solution. The dashed curve follows the other. These are local numerical alternatives at a supplied movement. No particular side was observed.* See [the energy and analytical check](elastica.md).

[Place a point](placement.md) uses the current time as a decision point. Try a new movement, compare what you could learn from a ruler and return to the experiment. This calculation has no access to later wire observations.

**When a dark neighboring wire wins.** After opening a movie, toggle **Trace a faint cable using nearby contrast**. The reader looks for thin features against both flanks. This changes only the starting trace. End tracking, recorded pixels and the later image evidence for fitting are unchanged. Compare both traces and guide the bend. Thick cable, specular lines, nearby edges and shadows can all break this assumption. The same filter works with the Light cable setting.

## Bring in your own cable

Use one flexible lead on a flat, uncluttered surface with strong luminance contrast. Keep both endpoints in the image. Fix the camera above the table. Keep the cable close to the surface without crossing itself. Use slow movements and hold the start still for the first quarter second.

| What you have | What to do |
|---|---|
| Two small colored dots | Put a saturated red dot at end 0 and a blue one at end 15. Avoid similar colors nearby. Measure the starting center-to-center distance in mm. |
| Two distinctive grips or printed details | Turn on **No colored dots?** before choosing the movie. Click the first end, then the other end. Pick a high-contrast detail attached to each grip. The local tracker can drift during fast changes, rotation or occlusion. |
| A tilted camera | Include a measured rectangle containing the entire motion. After reading the movie, choose **Correct a tilted camera**. Mark its corners clockwise from upper left and enter width and height in mm. The inferred end distance now comes from the rectangle. New projects measure XY from its bottom left. Older projects preserve their original lowest raster row as the vertical origin, within one rectified pixel. |
| Numbers instead of footage | Open a complete or driver-only [track CSV](#track-csv) or a saved project. |
| A depth camera and a mask | Use [the 3D workflow](depth.md). The tabletop reader cannot infer depth, over/under order or hidden topology. |

Use **Trace video → Choose local movie**. Record 1 to 60 seconds, or at least 4.25 seconds to enable an opening fit. The browser samples at 4 Hz and reduces the longest image dimension to at most 960 pixels. Its seeks approximate a playback clock. Variable frame rate, image stabilization and rolling shutter can bias results. The [separate recorded benchmark](video.md) checks presentation timestamps with FFmpeg.

If a feature is ambiguous, the reader pauses for a click. Stop and trim when an end is hidden. A good match can still be wrong. Check the opening trace and the later grips on **Footage**. The selected trace appears solid and a competing route can appear dashed. Click one missed bend to guide the image search or select **Clear guide**. Switch contrast if necessary. If two routes explain an occlusion, record a clearer view before using either.

**Scale matters.** For a square view without a measured rectangle, the reader assumes square pixels and constant scale. Measure the initial straight-line separation, even when the cable bows. The optional four-corner map uses a projective transformation of the selected plane and rectifies the five analysis images. Playback projects the predictions into the original images. Lens distortion, different fixture heights and lifting the cable can all invalidate this mapping. A four-point fit provides no independent calibration check. Place and measure an extra target inside the rectangle.

### What enters a prediction

- The local reader measures the two end features. A graph search proposes an initial curve with 16 approximately equally spaced positions and a small bending penalty. The second pose follows interpolated changes of the two ends. Turns default to zero. In **Change action**, rotation is a user assumption.
- The optional fit tests 24 models with different resistance laws, drag, socket restraint and retained curvature. It scores dark or light ridges at 0.75, 1.50, 2.25 and 3 seconds. Clipped normals receive the largest penalty. **Opening fit** keeps the original rod through 3 seconds. It uses the best opening setting thereafter, with the measured end motions.
- After the fit, ranks reflect relative image agreement. There is no measured friction coefficient or probability calibration. Shadows and other objects can win the image test. **Simulate with this law** applies a selected physical assumption from the start. This is a retrospective simulation of the supplied motion.
- Relative penalties describe quasi-static response in one plane, at one tick per quarter second. The solver closes the endpoints exactly, which can distort the realized edge lengths. Inspect **Peak strain**. A planar intersection can correspond to noncontact at different heights. No forces or collisions are solved. For one lead, the closest gap excludes segments fewer than four edges apart. For four leads, it compares distinct leads. Both calculations use interior segments with node indices 2 through 13.
- **Full project · private** keeps edits, original measurements, local preview frames and any completed additional reading. Save before switching sessions. The project can be large. Keep real projects and sessions off public repositories.

### Decide where to look

**Find one useful reading** uses the complete *supplied grip program* and the 24 weighted responses. It can select a time after the opening fit using the known action, without seeing the remaining interior pixels. This is a retrospective design calculation for a known motion. An operator without a planned path would need an online policy.

The planner compares transverse readings at nodes 4, 8 and 11. It maximizes the predicted reduction in the sum of later position variances at the other nine interior sites 2, 3, 5, 6, 7, 9, 10, 12 and 13. It assumes a noise scale of 4 mm or two analysis pixels, whichever is larger. Its linear calculation sums squared covariances with later positions divided by the variance of the proposed reading plus noise variance. A reverse accumulation of model inner products avoids constructing a large space-time covariance matrix. The [test](../tests/lens.cjs) compares this implementation with explicit sums.

At the suggested time, click a clear crossing on the ruler, or enter an independently measured signed offset. Positive points toward **+**. The update changes weights on the following ticks only. It uses a Gaussian error model on the transverse coordinate. When all alternatives miss by more than three assumed noise scales, the lab retains the weights and reports the mismatch. A gray-level ridge or a clicked crossing need not correspond to a material landmark. Record another view if multiple crossings, motion blur or an incorrect grip could explain the reading. The displayed change is a difference between estimates. Only independent observations can establish improved accuracy.

## Replay a public movie without its test tracks

Use Python 3.12, NumPy, Git, Make, C++17 and FFmpeg 7.1 on the command path, from the repository root. See [the release audit](audit.md) before obtaining public files. The command fetches eight calibration movies and their tracks plus one separate movie from the pinned [four-cable source](board-split.md). The test track is read only after saving the prediction and a receipt. No learned checkpoint, training service or PyTorch installation is needed. Reusing a prior avoids decoding the eight calibration movies again.

```sh
python3 -m scripts.one_movie --case 20261021_165246
```

Open `work/one-movie/replay/CableTable.html`. This is a **development** example on one profiled apparatus. The comparison uses the first image and current fixture positions inferred from the film, plus previous image evidence of relative turns. The violet line shows the request at the displayed sample. Its offset affects the following sample. **Next warning** can point to a questionable fixture. Check every grip against a measured reference. In the [25-take test](../results/video) the warning caught only 235 of 5,543 fixture discrepancies over 5 mm. Compare **Editable rod**, **One-image reconstruction** and **Image + strip sensor**. The latter two have an archive of eight previous takes. The terminal reports error on all 56 free nodes and separately on the 36 outside the allowed measurement addresses. Camera projections can still overlap.

Use a new `--out work/another-replay` for a different clip. The default case if omitted is `20261021_170550`. Supply `--no-video` to omit the embedded JPEG playback. With `--movie path/to/file.mp4` the input must use this same camera, resolution, 4 Hz clock and five-fixture arrangement. It receives no reference score. For other setups use the single-cable importer. Running `python3 -m scripts.feature_check` with the same `--base` as the first command tests the optional tracking kernel on all three development movies. It starts with five automatic dot locations, propagates texture and counts requests for corrections without actually applying manual resets. The browser supplies two user-selected locations and resizes the image. The development check does not validate that entire browser workflow.

## Diagnose a four-lead replay

With the same profiled rig and FFmpeg, try the separate [exploratory reconstruction](../results/exploratory/field). It uses local contrast in frame 0 and samples one moving line from each later usable camera frame. Estimated turns remain delayed. One command prepares the eight earlier calibration takes if necessary.

```sh
python3 -m scripts.field_lab --case 20261026_125511 --out work/faint
```

Open `work/faint/replay/CableTable.html`. Use **Image + strip sensor** and compare **One-image reconstruction**. The purple scan is a measurement request, and its marker shows the returned offset. It can land on another wire. The first new reading can affect the next tick only. The sensor is specific to the recorded action. Editing grip motion turns it off.

Open **Check the coordinate origin**. Enter the measured X and Y of the initial hub in mm, or use the first tracked hub if it exists. Compare the discrepancy on the other four plugs. This operation charges one measured XY point. The same translation applies to every predicted position and both projection maps are updated. Neither the recorded points nor any camera pixels change. Inspect motion separately because a constant shift cannot correct deformation. Use **Undo alignment** to restore the camera origin. The project remembers the adjustment. Apply it before choosing **Updated from one point**.

Use `--base work/board` to reuse a completed calibration, `--no-video` to omit the photo panels, or `--movie PATH` instead of `--case` to process an unscored local capture matching this exact camera and rig. The field command writes private sensor logs and model data under `work/`. For a phone movie use **Trace video** instead.

## Track CSV

Use `tick,cable,node,x_m,y_m`, optionally followed by `turn_rad`. Number ticks from zero, cable 0 alone or 0–3, nodes 0–15. Every cable needs all 16 positions on ticks 0 and 1, then both endpoints on every tick. Add either all remaining inner positions or none. Turns are changes relative to tick 1. Give them on every endpoint row alone when using the sixth column. File order is unimportant. Do not supply missing or duplicate positions. To get a working template and compare native calculations, run

```sh
make -f native/planar.mk board
make -f native/buckle.mk buckle
python3 -m scripts.table_lab --example --out work/table-example
python3 -m scripts.table_lab --capture work/table-example/capture.csv --out work/my-track
python3 -m forge.table work/my-track/program.planar.json --out work/response.csv
```

To attach an exact 4 Hz movie, add `--movie file.mp4 --targets points.csv` to the capture command. Use `x_m,y_m,u_px,v_px` for at least eight targets spanning the plane in the original frames. The fit is quadratic. Check the reported in-fit residual and reserve separate targets to check its accuracy. Supplying a scored [table experiment](board.md) with `--case` instead builds a private comparison of tracked starts, reconstructed starts, a single revealed coordinate and two optical scans.

| Export | Contents |
|---|---|
| Simulation model | `rf-planar/1` with two starts, 4 Hz commands, angles and one law. `rf-planar/2` additionally stores a signed branch choice per lead. Neither includes reference interiors following the start. |
| Forecast CSV | The active positions, including any optical updates. A stored forecast does not define a simulator for a changed action. |
| Capture CSV | Supplied tracker coordinates when available. Inferred turns are omitted for an independent tracker comparison. |
| Input session | Source program, comparison paths and readings, without embedded images or interactive move adjustments. |
| Full project · private | An `rf-table-project/1` record with playback images, choices, active frame and edits. Opening checks the original and edited simulation inputs. |

## Developer checks

The checked-in standalone file is generated. Rebuild it after edits. Use a WebAssembly-capable Clang and linker for the optional `wasm` targets. Use Node 22 or later for these checks.

```sh
make -f native/planar.mk board
make -f native/eye.mk eye trace
make -f native/patch.mk patch
make -f native/buckle.mk buckle
python3 -m scripts.table_lab --build
node tests/table.cjs
node tests/table_ui.cjs
node tests/vision.cjs
node tests/patch.cjs
node tests/plane.cjs
node tests/buckle.cjs
node tests/lens.cjs
node tests/project.cjs
node tests/movie_input.cjs
```

Add `make -f native/NAME.mk wasm` for each of `planar`, `eye`, `patch` and `buckle` before bundling to recompile the WebAssembly. The optional commands `node tests/film.cjs work/movie-test` and `node tests/movie_input.cjs --canvas` also need `@napi-rs/canvas`. They exercise an MP4 round trip and the practice dialog through an offscreen canvas. The inert-control tests do not exercise browser layout, pointer capture or the installed browser's codec.
