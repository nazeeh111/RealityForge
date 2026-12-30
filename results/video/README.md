# A whole recording in, a motion estimate out

**A mechanical forecast improved on all 25 recordings when it used errors from earlier motions of the same apparatus.** With video-only input at test time, position error fell from **23.354 to 19.365 mm**. The median paired gain was 3.713 mm and the range was 0.836 to 6.469 mm. The complete workflow failed the stricter criteria for replacing external tracks.

![All 25 motion estimates with a video-only rod, a video-only hybrid, and a hybrid given tracked initial shapes and endpoint positions.](takes.svg)

The video measurements start from a registered five-fixture layout, two optical maps and eight archived demonstrations. At test time the estimator takes one opening frame to infer the four shapes and uses the movie to read current grips and previous fixture rotations. No free-coordinate labels from that take are available during prediction. The full [protocol](../../docs/video.md) and [freeze](https://github.com/nazeeh111/RealityForge/commit/05265c7504cb529ce161e07511b1290ffdd1c271) cover the alternatives, sensor budgets and failures. The [tracked study](../board) and this experiment use **the same 25 recordings** and score the same 3,958 time steps. These data cannot establish transfer to a new rig.

## What the camera missed

The camera initialized on all 25 takes, but mean disagreement with external fixture positions was 4.734 mm against a 3 mm limit. The mean of within-take 95th percentiles was 6.093 mm against 6 mm. The peak was 23.381 mm against 30 mm. The comparison includes the shared hub once. The simple dot tracker averaged 10.613 mm.

**Check the positions even if there is no warning.** Of 20,040 fixture samples, 5,543 differed by over 5 mm. Warnings identified only 235 of them. Of the 1,782 warnings, 13.2% coincided with this discrepancy. All 2,550 fixture samples on the middle date differed by over 5 mm. That date contains all 1,114 discrepancies over 20 mm. Neither stream supplies independent ground truth about the camera.

## What the models missed

- The model with a movie and no test tracks lost to two tracked poses plus tracked grips in 24 of 25 takes. The mean penalty was **5.700 mm**, the 90th percentile was 22.518 mm and the worst penalty was 59.889 mm.
- Compared to using the same reconstruction with tracked endpoints, the video-only model passed the practical margin. Its apparent mean advantage of 4.253 mm had a median of just 0.154 mm. The two largest gains account for 83.7% of the net saving. That result cannot establish better physical tracking.
- For the video-only model, adding the archive lowered one-second displacement error from 3.387 to 3.005 mm, edge-vector error from 7.882 to 6.742 mm and last-quarter error from 24.553 to 20.097 mm. The mean of per-take peak position errors remained 155.728 mm. The archive can supply a useful response while missing an individual wire by a large amount.
- On the 36 locations outside the optical measurement menu, cycling a line improved 20.220 to 19.106 mm versus 20.028 mm for the best fixed site. These miss the relative threshold. The 20 mm target-view miss rate of 19.3% versus 20.0% for the best rival failed its gate.
- With additional whole images in the opening interval, a mixture of 24 visually fitted models scored 26.497 mm on the suffix from tick 17. The rod reached 24.692 mm and the archive method 20.286 mm on that same suffix. The suggested extra line reading scored 26.902 mm. An identifiable image feature can be a poor guide to material behavior.

[Receipt and forecast hashes](receipt.json) · [All decisions](decision.json) · [Per-take errors](motion.csv) · [Motion means](motion_means.csv) · [Later estimates](adaptation.csv) · [Tracking warnings](instruments.csv) · [Paired sensitivities](diagnosis.json)

## Recheck

Run `python3 -m scripts.check_tables` to reconstruct both decisions and verify that their common comparison scores agree. `python3 -m scripts.camera_audit --show` prints additional descriptive checks. The plot comes from `python3 -m scripts.plot_takes`. All three commands work without the movies. To reconstruct a reserved case on the original recording with FFmpeg, run `python3 -m scripts.one_movie --case 20261021_170550`. Keep local playback and forecasts private.

The [additional phase timings](costs.csv) sum to 128.54 process and 201.72 child CPU seconds. They include the two movie passes, reconstruction and prediction, opening fits, scan policies and prefix audits. Shared calibration is in the [tracked study](../board/costs.csv). Summed wall time was 10,710.49 seconds under contention. The video scorer, repeated work after interruption, setup and human inspection are outside that total. The same host held the predictions and tracks. The protocol provides replayable checks without independent custody.
