# How close could the rope get?

Open the lab, choose **Open → Reach a target shape**, then **Plan**. The built-in example uses two synthetic depth maps. Amber is a stationary goal. Teal is the simulated cable. **Show static fit** draws a violet curve which solves a simpler geometric problem approximately. It may be impossible to produce by pulling the cable.

- **Change the displacement limit** to test a new search radius about the initial upper grip. It limits the magnitude of the displacement at each instant. It does not limit total travel, speed or load. The existing replay keeps its old action until you choose a new path.
- **Compare paths** evaluates a hold, a direct move and a local search. Choose any row to replay. The score averages the interior point gaps over the last ten samples and takes the worst of the loaded mechanical models. The timeline uses the model currently displayed, which can be a weighted mean. Undo restores the previous action.
- **Check the fit** before experimenting. The starting tube, length, landmark identity, endpoint order, plane orientation and zero velocity are hypotheses. Verify grip identity with distinct markers. If the fitted surface goes below the estimated plane, check the plane and tube radius independently. The estimated plane defines an orientation and applies no force. Adding a contact plane changes the simulation.
- **Save geometry check** exports the assumptions, an inequality and a candidate placement. These contain derived geometry. Keep both the file and original session local. The mathematical bounds apply to the inferred points with the specified correspondence. They have no statistical coverage guarantee. The digits describe a numerical computation, not depth precision.

See [depth import and the frozen protocol](depth.md) for the required depth, mask and camera files. Recreate the built-in example and check the exported inequality on a CPU with Python, NumPy, Make, a C++17 compiler and Node.

```sh
mkdir -p work
make
python3 -m scripts.shape_example --out work/shape.world.json
node scripts/reach.cjs web/shape.json work/geometry-check.json
python3 -m forge.reach web/shape.json work/geometry-check.json
node tests/reach.cjs
```

To verify a check from the editor, use the same command with the original JSON and the downloaded check. The optional last argument to `scripts/reach.cjs` is a displacement radius in millimetres. Without it the script reads the original search radius. A world exported for simulation has no goal. Keep the original depth session for verification.

## How to read the two bounds

The lower grip pair stays fixed. The upper pair can translate by a vector of length at most $R$. The objective is the mean Euclidean distance to assigned targets at the $m$ interior points, excluding both grip pairs. Each span may shorten freely. No span can lengthen by more than 5% of its **initial** length. This is a user assumption about geometry, independent of the fitted rest lengths and bending laws. The interval ignores acceleration, gravity, stiffness, contact, collision avoidance, the search's chord restriction and whether a path to the final placement exists.

Use the initial positions of the two inner grip points as $g_0,g_{m+1}$ and the assigned interior targets as $g_1,\ldots,g_m$. Let $L_j$ be 1.05 times initial span $j$ and $c_j=L_j+R\,\mathbf 1_{j=m}$. Moving the last grip within a ball is equivalent, for this static problem, to increasing the last span's limit by $R$. The first and last outside spans translate rigidly with their grip pairs. Set $d_j=g_{j+1}-g_j$.

Choose any vectors $p_0,\ldots,p_m$ with $\|p_i-p_{i-1}\|_2\leq 1$ for $1\le i\le m$. For the optimal mean gap $E$,

$$
mE \ \geq\ \sum_{j=0}^m \left( p_j^\top d_j - c_j \|p_j\|_2\right).
$$

Indeed, let $e_i$ be the interior displacement from a target to a candidate point and set $e_0=e_{m+1}=0$. The candidate span is $d_j+e_{j+1}-e_j$ in the enlarged final-span problem. Its dot product with $p_j$ is at most $c_j\|p_j\|_2$. Summing and collecting the terms involving each $e_i$ bounds the right side above by $\sum_i (p_i-p_{i-1})^\top e_i\leq\sum_i\|e_i\|_2$. This proves the bound for every allowed shape. It also bounds a time average if the constraints hold at every scored instant.

The [search](../web/reach.js) uses 600 iterations of the [Chambolle–Pock algorithm](https://doi.org/10.1007/s10851-010-0251-1) to propose vectors. It rescales and quantizes them and uses integer arithmetic for a conservative lower claim. To get an upper bound on the same relaxed optimum, it finds an actual set of interior positions, places a translated grip in the allowed ball and mixes the placement with the starting pose until all spans fit. Convergence is unnecessary. A wide gap between bounds means the numerical search has left uncertainty. The [independent checker](../forge/reach.py) uses exact fractions of the binary64 inputs, squared inequalities and outward-rounded square roots. It checks the lower and upper claims independently. The output refers to the radius stated in the file. Verify this radius against the intended action.

## Evidence on two public snapshots

The [frozen check](../results/depth/geometry.json) used the source snapshot of [PhysTwin-MPC](https://github.com/Jianghanxiao/PhysTwin-MPC/tree/2f1ce730b51b7ea873b68d5e13e45ba304220641). The other pose informed development. The corrected tube had 1.800 mm median radial discrepancy on 1,248 withheld depths against 2.285 mm for a shift by one radius along the viewing ray. Its 0.485 mm gain fell short of 0.5 mm. It also missed 158 rays against 138 and had 7.041 mm capped mean depth discrepancy against 6.916 mm. **The proposed reconstruction failed its criteria.** Mask overlap was 0.851 versus 0.852 on the input masks. These are spatial checks on a single camera, with no truth about the back of the rope.

In [simulation](../results/depth/summary.json), the worst of four models gave 197.42 mm at hold and 172.15 mm with the direct move. Among 50 candidate paths the selected one gave 138.85 mm. The upper grip remains far from its goal. The maximum final grip discrepancy was 275.79 mm. The target was 52.90 mm shorter than the 413.12 mm initial fit. Both fitted tubes penetrated their putative supporting planes by about 10 mm. Clearing that plane was never a constraint. The motion is unobserved. Even a perfect search over this class must miss at least one grip target by 244.14 mm at this radius.

The unconstrained replays placed free points' inferred surfaces 56.72–62.79 mm below the assumed plane. Peak sampled extension was 4.274%. A separate post hoc replay kept the same selected grip path and used a plane at the initial lowest surface (−10.24 mm), with friction 0.4. The worst score changed only to 138.60 mm despite 183–692 free point and time pairs activating contact per model. A lower plane (−30.24 mm) gave 138.31 mm. A plane at zero gave 138.53 mm but conflicted with the imposed grips, which still penetrated by 10.24 mm. These are sensitivity checks in a point contact simulator. A real contact decision requires independent plane and radius calibration, force measurements and observed motion.

**Post hoc sensitivity.** A separate [calculation](../results/exploratory/geometry-limits.json) asks if static geometry alone explains the miss. Its radius is approximately 140.461 mm, as in the frozen simulator search. The following bounds apply to different tasks and cannot revise the original score.

| Target assumption | Static optimum bracket (mm) |
|---|---:|
| Original endpoint order and camera axes | 54.349–54.351 |
| Reverse ends and align the new first endpoint | 167.800–167.812 |
| Rotate about vertical to match horizontal endpoint directions | 48.079–48.080 |
| Reverse ends and rotate | 76.172–76.186 |

With the original correspondence, increasing the cap to 200 mm gives 30.154–30.155 mm. At 300 mm it gives 4.935–4.936 mm. A small static gap is not evidence that a robot can reach the goal. Even perfect interior agreement can leave both grip poses inconsistent. Independent calibration of yaw and endpoint markers would discriminate between these hypotheses.

After [obtaining the snapshots](depth.md), the commands below regenerate all four target hypotheses, eight private witnesses and a summary. The source release is not redistributed. The independent checker verifies each static bracket before the script saves the summary. The output includes the actual input file digest and a separate set of simulated support checks. The latter require the compiled native solver.

```sh
python3 -m scripts.geometry_limits
python3 -m forge.reach work/rope-depth/reach.world.json work/geometry-limits/original-0.json
node tests/reach.cjs work/rope-depth/reach.world.json
```
