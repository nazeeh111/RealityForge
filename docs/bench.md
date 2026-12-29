# Refit a sensor response

Use the separate sensor bench to study the measured reaction of one flexible cable-driven joint under a fixed load and mounting. It can fit empirical gains from a few force and moment readings, play a full reference in sync, compare two competing fits, and choose one additional calibration time for a particular goal. The cable editor remains the place to change the geometry of a tracked cable. This device has no released shape labels.

## Open an example

Open `web/bench/index.html` in a clone for a self-contained synthetic exercise. Keep its neighboring files in place. For a **private, single-file replay** of the first 15 g [recording](https://github.com/Li71226006/CD-CJME/tree/716bffceb7f72e6443b9b495a46845885bea9c7b), install NumPy and run from the repository root.

```sh
python3 -m scripts.force_lab
python3 -m forge.bench work/force-lab/bank.response.json \
  --angles work/force-lab/angle.csv --out work/bench-forecast.csv
```

The generator obtains the pinned training file and the selected test split from the GitHub API. If necessary, it uses an existing GitHub CLI login for API access. No downloaded code is executed. It checks all 28 displayed combinations against the [benchmark](../results/tendon). Use `--case 10g_2 --out work/other-bench` to try another. Four trials at each mass are indexed from 0.

Open `work/force-lab/SensorBench.html`. The file includes the full observation and the learned profiles. Do not publish these or their derived exports. In this interface every error refers to the same 4,000 samples after the 20-second calibration window. For the start-only option this is the `start_tail` row in the benchmark. The separately reported `start` score begins at the third sample.

## Inspect an explanation

1. Select a force or moment component. Use **Play**, click a plot or use the time slider. The shaded region is available for calibration. Small marks indicate the times actually used. Observed values elsewhere serve only as a reference. Use **Zoom to 10 s** for shorter changes.
2. Switch from the first 16 readings to 16 spread over the window. The upper metrics summarize the three-component vector error. The cursor shows one signed component and its absolute discrepancy.
3. Try **Replay by phase** and **Fixed bank of elements**. Phase replay uses just the first two nominal angles to identify each previous command period. This is a strong control for these particular repeated programs. On a new waveform choose a history-dependent model. The trajectories of the colored curves are conditional sensor fits. No material parameter or local contact is directly measured.
4. Pause at a target time. The two violet traces are entire alternative fits, each at the same loss tolerance. They maximize and minimize the selected scalar response at the cursor. The extra reading is proposed without consulting its recorded value. **Add one reading** reveals that six-axis observation from the already recorded calibration interval. Check whether error actually improves. Undo it or repeat for up to eight additions.
5. Change the angle gain. This scales the program after calibration, ramped in over one second. The action edit switches phase replay to the fixed bank and removes the observation comparison. Such changes are **simulations**. Larger angles can fall outside the profile family, and no constraints on actuator feasibility are applied. Returning to the original program restores the reference. Changing the model or schedule discards exploratory additions.

The software has the full recording in memory for playback. A retrospective choice made after examining the reference cannot be used as evidence of prospective accuracy. The registered study and its eligibility rules are separate.

## Why a fit can have alternatives

Let $H$ be the positive definite normal matrix of the regularized joint fit after the chosen readings, $\hat p$ the minimizer, and $a$ the row mapping parameter changes to the selected physical component at the cursor. A loss increase of at most one allows

$$
 (p-\hat p)^\top H(p-\hat p)\leq1,
 \qquad p_\pm=\hat p\pm\frac{H^{-1}a^\top}{\sqrt{aH^{-1}a^\top}} .
$$

These are the two extremizers by Cauchy–Schwarz in the metric defined by $H$. The displayed half-width is $\sqrt{aH^{-1}a^\top}$. The weight scales in the [protocol](tendon.md) set the size of this ellipsoid. It is a sensitivity to changing parameters at a chosen loss tolerance. It has no probability or physical coverage guarantee. Each alternative is extremal at the cursor alone. Their traces can cross.

For each unused time on the 0.4-second design grid let $U$ contain its six standardized rows. With $P=H^{-1}$, the decrease in squared half-width is

$$
 (UPa^\top)^\top(I+UPU^\top)^{-1}(UPa^\top).
$$

The viewer selects the greatest decrease for the chosen time and component. The precommitted experiment instead minimized a sum across **all three force components and the entire suffix**. It lost to uniform timing. The [mismatch analysis](../results/tendon#why-can-a-better-design-criterion-lose) shows why sharpening this criterion may have little benefit. Independent noise, a correct model family and a repeatable apparatus remain assumptions.

## Your measurements

Use four completed runs on the same setup, ordered as two unloaded and two at 5 g, followed by the reference run at a known 5–15 g load. Each CSV must contain exactly 5,000 rows at 50 Hz, nominal absolute angles within 60 degrees and this header.

```text
angle_deg,fx_N,fy_N,fz_N,mx_Nm,my_Nm,mz_Nm
```

Use a common sensor frame, stable tare, known gravity direction, fixed clock and the same start procedure. Keep the unloaded and loaded runs distinct. Use an independent instrument to check timestamps, mounting changes, orientation and applied load. Use repeated programs for phase comparisons. The software cannot infer transient misalignment or the true drive geometry.

```sh
python3 -m scripts.force_lab --files work/bare1.csv work/bare2.csv \
  work/load1.csv work/load2.csv work/reference.csv \
  --grams 10 --out work/my-bench
```

In a non-phase model select **Response model** under export. The portable `realityforge.response/1` document has a 36 by 6 coefficient matrix, schedule and settings. It contains neither later commands nor a measured response trace. It can still disclose sensitive fitted parameters. Pair the export with **Angle CSV**. Replay from the beginning so that the five sliding states evolve through the same first 20 seconds. Earlier command changes require a new calibration. `python3 -m forge.bench my.response.json` also accepts one `angle_deg` column on standard input and writes forecasts to standard output, flushing each predicted row. A period is 5,000 samples. The first 1,000 initialize the readout, and no scored forecast is printed during this interval. Reject incomplete input. The program is for analysis only and has no device-control interface.
