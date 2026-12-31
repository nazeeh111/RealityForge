# Keep a cable estimate going through a sensor outage

A scheduled marker can disappear behind a grip. Its last measured location may be a poor estimate of where it is now. The optional receiver changes the correction at each tick to use just the readings that have arrived. It returns to the grip-only model if no scheduled history is available. It never revises an earlier forecast or inserts estimated readings in the log.

## See where the receiver has information

Open **RealityForge.html → Open → Cycle between markers**. Choose **Model → Try a sensor outage**. The exercise omits half a second of readings and some isolated packets and gives the rest one to five ticks of delay. It starts playback inspection at the longest interval without usable history. Compare **Grips only** with **Cycle**, advance a frame at a time and use **Restore full sensor log** to see the difference at the same instant.

- The strip summarizes a completed replay. Teal marks bins with arrivals on every tick. Violet marks a gap bridged using older observations. Amber means at least one tick in the bin had no usable reading. A reading need not be usable at every age.
- The violet ring in the 3D view shows the newest capture delivered on that tick. A burst can contain several points. The estimator takes all eligible readings in that burst into account.
- The two starting poses, four grip markers and every scheduled sensor location are excluded from the error score. The amber cable is the full reference. With a program and a separate CSV alone you can inspect motion but cannot calculate that error.

For a **real recording with simulated link failures**, run the following in a fresh folder name after checking the [data terms](audit.md).

```sh
python3 -m scripts.one_scan --with-gaps --run work/cycle-arrivals
```

Open `work/cycle-arrivals/RealityForge-Cycle.html`. The DLO2 demonstration retains 381 of 497 scheduled readings. Error on the five unsampled points in this take is 6.244 mm, versus 18.980 mm with grips alone and 3.200 mm on the original full cycle. The estimate uses recorded grip paths and a subsampled recording. The interrupted schedule is a software test. There is no independent physical measurement of camera performance.

## Use another capture

Follow the [one-channel guide](cycle.md) to prepare eight complete calibration captures and a reserved take at 100 Hz. Fit the same program with `--with-gaps`. Keep the full test response with the evaluator. For an anonymous predictor, supply a world containing only the known layout, two starting poses and masked grip paths. For a stream without future grip positions, use the initializer below.

```sh
python3 -m forge.scan fit work/boundary.json \
  --calibrate work/cal-0.json work/cal-1.json work/cal-2.json work/cal-3.json \
              work/cal-4.json work/cal-5.json work/cal-6.json work/cal-7.json \
  --with-gaps --out work/receiver.json
python3 -m forge.scan schedule work/receiver.json --out work/schedule.csv
```

**Keep the acquisition address.** A timed CSV has the following header. In this 12-marker example points 3, 6 and 9 cycle in that order. Frame 3 was lost. The sample captured at frame 4 reached the receiver after the one from frame 5. The actual schedule and clock are part of the experiment.

```csv
arrival,frame,id,x,y,z
3,2,3,-0.119,0.006,0.124
6,5,3,-0.120,0.008,0.123
7,4,9,0.139,0.002,0.145
```

Use **metres** in the program coordinate system. Both clocks start at zero. Collect at ticks 2 through the penultimate tick, with arrival at least one tick later and before the end. Sort by arrival, allowing ties. Omit lost packets. Keep deliveries after the horizon in a separate instrument record. Do not use a later position to fill a blank row. A CSV containing only the header produces the grip-only forecast. Duplicate captures, wrong marker IDs, impossible arrivals and invalid positions stop import. A regular `frame,id,x,y,z` CSV still requires the complete original schedule.

Open the program JSON in the 3D lab. In **Model** choose **Attach sensor log** and select the timed CSV. To save this work, export **Sensor program** and **Timed sensor log** separately. The former strips readings and reference poses. A saved session can include both. Keep all files private.

## Check the estimate outside the editor

```sh
make
python3 -m forge.delivery replay work/receiver.json work/arrivals.csv --out work/estimate.csv
make -f native/stream.mk
python3 -m forge.stream compile work/receiver.json --with-gaps --out work/receiver.rfs
python3 -m forge.delivery frames work/receiver.json work/arrivals.csv --out work/incoming.txt
build/stream work/receiver.rfs < work/incoming.txt > work/live.csv
```

Use fresh output names, including for shell redirection. A nonzero exit or short file is a failed run. The C++ receiver accepts one line per tick starting at 2. Each line contains the tick, four grip positions in the model's order, a count and that many groups of capture tick, marker ID and XYZ. Send zero groups when nothing arrived. Never resend a group. A group more than nine cycles old has expired. The CSV adapter counts these and omits them from the native stream. The receiver rejects an out-of-window group sent directly. The receiver answers each line before the next. Its pipe test excludes acquisition and device transport. Shared-machine latency sometimes exceeded 10 ms.

To initialize **before a command exists**, use the [two-pose format](cycle.md) and `python3 -m forge.stream init work/start.json --calibrate work/cal-0.json work/cal-1.json work/cal-2.json work/cal-3.json work/cal-4.json work/cal-5.json work/cal-6.json work/cal-7.json --with-gaps --out work/receiver.rfs`. It cannot know if an apparent calibration recording will also be used as the future test. A custodian must enforce identity and time separation independently. Save all calibration digests, sensor settings, command inputs, raw log and output hashes with an independently timed receipt. Retain a complete masked program for replay and verification.

```sh
python3 -m forge.delivery score work/receiver.json work/arrivals.csv \
  --forecast work/live.csv --forecast-hash "$FORECAST_SHA" \
  --reference work/reference.json \
  --calibrate work/cal-0.json work/cal-1.json work/cal-2.json work/cal-3.json \
              work/cal-4.json work/cal-5.json work/cal-6.json work/cal-7.json \
  --out work/score.json
```

The evaluator checks the submitted estimate against a replay, the drive and the starts before scoring. The optional calibration list checks exact duplicate trajectories and 25-frame matches with the test. Stationary holds can also repeat. This screen cannot establish provenance, detect near copies or prove that training used the supplied data.

## How the update works

At each sampling phase the [original filter](sweep.md) uses four groups of residual positions. The first group consists of the last cycle of scheduled positions, newest first. The others are one, three and eight whole cycles earlier. Each residual is measured minus predicted position in the horizontal grip frame at **capture**, even when delivery is delayed.

Write $u$ for the row of raw residuals and $T$ for the invertible matrix that forms $uT=[u_0,u_0-u_1,u_1-u_3,u_3-u_8]$. The original regularized feature normal matrix is $G$. It includes the noise correction if requested. The fit stores an additional scaled inverse matrix $P\propto TG^{-1}T^\mathsf{T}$ per phase. At each tick let $M$ contain all missing coordinate indices and $O$ all available ones. Values before the first possible capture are known zeros. For this calculation alone fill

$$
u_M^\mathsf{T}=-P_{MM}^{-1}P_{MO}u_O^\mathsf{T}.
$$

Applying the full linear map to the resulting vector gives exactly the prediction of the same penalized least-squares objective with coefficients on $M$ constrained to zero. To verify, write the raw normal matrix as $H=T^{-\mathsf{T}}GT^{-1}$. For full raw coefficients $D$ the restricted coefficients on $O$ solve $H_{OO}D'_O=(HD)_O$. The identity $HP\propto I$ gives $D'_O=D_O-P_{OM}P_{MM}^{-1}D_M$. The original prior and full penalty matter. Clipping, shape projection and the no-data fallback occur afterward.

This is linear algebra applied to the existing receiver. Pattern-dependent regression with missing variables is established work, including [Le Morvan et al.](https://proceedings.mlr.press/v108/morvan20a.html). The fitted moments do not model how occlusion relates to actual motion. Changing timing, slipping grips, unrecognized addresses, different cameras and a shared tracking error can still defeat the estimator. [Inspect the real-trajectory stress tests](../results/exploratory/delivery) for the cases where interpolation won.
