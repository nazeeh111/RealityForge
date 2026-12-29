# Predicting a different grip from the loaded starting shape

## Prospective question

On two familiar branched harnesses, can a fixed model initialized about the *observed loaded pose* predict the response to additional grip trajectories better than transferring calibrated absolute shapes or laws? The [split](regrasp-split.md) was registered before development. This document and the [code lock](../experiments/regrasp/lock.json) must be public before decoding the 74 further motions. The 30 older middle-grasp tests are now development examples. Their [original verdict](../results/recorded/decision.json) stands.

We used those 30 to inspect motion near the support, variations in apparent marker spacing and failures of a learned correction across grip frames. We tried multiple model families, coordinate systems, reference motions, interpolation schemes, penalties and branch rules. The chosen settings are common to both specimens. The pilots guided method selection, including how to initialize a missing point. No per-object pilot coefficient, lookup pose or calibration residual carries over. The pilot is *not* independent evidence. This is a test of additional trajectories of the same specimens under a familiar change of support. Nothing in this test establishes a new contact type, new-object accuracy or superiority to a published system.

## Information, grouping and custody

- Use the known, labelled tree and sampling interval. Use the [named](../experiments/regrasp/roster.json) eight end-grasp calibration clips per object. Allow the original development-only proposal bank. No other fitted model or checkpoint. In particular a public checkpoint may have trained on these files.
- Give each main estimator the two initial poses at samples 0 and 1. Through sample $t$ impose three XYZ positions, the interior pin $a$ and the last two trunk markers $b,c$. These are realized trajectories. Motion of the grips might depend on forces from the harness. Forces, roll, sticking, joint stiffness, and what the robot would have done under another load are unknown.
- For BDLO1 use $(a,b,c)=(2,11,12)$, 20 vertices, 44 motions from three named acquisition groups of sizes 16, 12 and 16. For BDLO3 use $(3,10,11)$, 17 vertices and 30 motions from groups of sizes 11 and 19. Indices start at zero. Predict all 498 remaining 100 Hz samples of every motion. No clipping favorable windows, later updates or trial-to-trial state.
- Within the new set 31 pairs on BDLO1 and 18 on BDLO3 have a shared acquisition name and a gap at most 500 samples. Retain all. Test each consecutive 25-sample block against every earlier recording of the same object in the [sensor study](../experiments/sweep/roster.json), including its embargo, and against previous targets here. Exact overlap with earlier data incurs a failure and no forecast. Report matches among new clips. These checks cannot rule out near duplicates or neighboring dynamics. There is one opaque earlier filename.
- The preparer writes calibration, starting observations plus driver, addressed single-coordinate queries and outcomes to distinct files. Every free position in the driver array is zero. For each object commit the redacted predictions first, each one-scalar condition separately, then the full-start estimates. Run the temporal network in a second process. Each stage links the previous digest. The predictor receives no outcome or future response. On the first valid motion per specimen, replace each full driver with 3, 47 and 211 samples. All successful predictions on the shortened interval must match within $10^{-9}$ m, or $10^{-4}$ m for the float32 neural net. This guards against future-command dependence. The main predictions are retained locally in binary64.
- Before reading any outcomes for scoring, verify both objects' full prediction inventories and hashes. Rebuild every input from the pinned release, including calibration order, masks, scalar values and all reference responses. Check native replay of the main estimator and both extreme twist perturbations. This is software separation under one operator. A prospective laboratory needs separate custody as in the [independent protocol](validation.md).

## Mechanics and assumptions

Let $p$ be the observed position at sample 1. At each later tick independently solve for a displacement $u$ on $a,\ldots,c$ with the three imposed displacements fixed. For a positive reference length $\ell_i$ let $h_i=\ell_i/\operatorname{mean}(\ell)$ on the active span, $D_i u = u_{i+1}-u_i$ and

$$
 B_i u=\frac{D_{i+1}u/h_{i+1}-D_i u/h_i}{\sqrt{(h_i+h_{i+1})/2}}.
$$

Use the objective

$$
 2E=\sum_{i=a}^{b-1} \|B_i(p+u-q)\|^2
    +\eta \|D_a u/h_a\|^2
    +k\sum_{i=a}^{c-1}\frac{(\|D_i(p+u)\|-\ell_i)^2}{h_i}.
$$

`loaded` sets $q=p$, $\ell_i=\|D_i p\|$, $k=50$ and $\eta=5$. The terms penalize a change of slope differences, motion of the first outgoing span relative to the pin, and changes in length. This defines an incremental position model in the laboratory frame. It is not a stored elastic energy in joules. Its coefficients are dimensionless. A rigid rotation of the active cable relative to the initial shape can cost energy. Gravity and prestress are represented only by the initial pose. The model has no inertia, self-contact, wall reaction, branch feedback, friction or rigid-grip orientation measurement. It cannot predict lag under a stationary command. Short-tail points $j<a$ translate with $a$. This is an assumption motivated by development data. They are predicted and scored, never imposed.

Initialize with the cubic blend $3s^2-2s^3$ of the $a,b$ displacements using fractional measured arc length $s$ along $a$ to $b$. For each tick alternate 12 times. Project each current edge to length $\ell_i$ in its current direction, falling back to the initial direction if needed. Holding projections fixed, solve the resulting quadratic over free increments by Cholesky factorization. Reuse factors across ticks. The squared distance to a fixed point on the length sphere bounds the squared distance to that sphere above, with equality at the projection step. Minimizing the bound decreases or preserves $E$. This local-global technique follows [projective dynamics](https://doi.org/10.1145/2601097.2601116). Neither convergence in 12 steps nor reduction of experimental error follows.

Side arms retain their sample-1 shape. Start with the shortest proper rotation $R$ from the initial to current first active tangent. If $S(v,w)$ denotes the shortest rotation between directions, transport to the next edge by $R' = S(t_i,t_{i+1})\,R\,S(t^0_{i+1},t^0_i)$, where $t^0,t$ are initial and predicted unit edge directions. At each attachment $j$ apply the same construction from the incoming edge to the centered tangent through $j-1,j+1$. At the last edge compute the signed principal axial discrepancy $\theta$ between transport and the shortest rotation there. Add $(j-a)\theta/(b-a)$ about the current centered tangent before applying the rotation to each initial branch offset. The interpolation is by index. Reject undefined or nearly antiparallel rotations. Report large closures, principal-angle wraps and the largest simultaneous one-step changes of driver and tip positions at those wraps. The method uses parallel transport related to [discrete elastic rods](https://www.cs.columbia.edu/cg/rods/index.html), without a torsional constitutive fit.

### Identifiability

Given this model, rotating a branch about its tangent does not change the trunk or driver. With unmeasured additional endpoint rolls in $[-\alpha,\alpha]$ and fixed winding branch, the extra rotation is a convex combination of the two. A point at perpendicular radius $r$ moves at most $2r\sin(\alpha/2)$ for $\alpha\leq\pi$. Equal extreme endpoint rolls attain that radius. Test $\alpha=20^\circ$ in both directions. Report the fraction of observed tips outside the ball. Also compute the *optimistic lower bound* on mean tip error by fitting a separate roll to each true tip at every step, both unrestricted and limited to this angle. A rotation can change only the polar angle in the normal plane. Clamp the target angle to the allowed arc and keep axial offset and radius fixed. This uses outcomes for diagnosis only. These radii are sensitivity limits under the stated assumptions, with no probability or protection against trunk or arm-shape error.

## Controls and information budgets

There are 115 trajectory methods. The primary comparison uses `loaded` against the **best balanced mean of 69 specified rivals** in [`conventional()`](../experiments/regrasp/models.py). No test score enters any prediction. Each method may run on one CPU thread with the same calibration and observation ceiling. Count actual costs, including shared work. This is not equal elapsed time.

1. Rigid yaw transport, a cross-validated delay regression with and without five length projections, a causal dilated temporal convolution (160 epochs, seed 593, two selectors evaluated every five epochs on two whole held-out calibration clips, one scoring raw outputs as originally, the other scoring the deployed initial correction), the initial cubic alone and bending with no stretch penalty. Both geometric controls use the same branch transport.
2. Twelve reference-based equilibrium solves. Retain median end-grasp segment lengths over 4,000 poses. Choose the nearest complete calibration configuration to the second starting pose after centering and horizontal yaw alignment on the trunk ends. Restore that pose to the current initial frame and use its trunk as $q$. Keep the same branch transfer and short-tail assumption. Scan the Cartesian product $k\in(4,50,500)$, $\eta\in(0,0.5,5,100)$ in the displayed order, last index fastest (`earlier_00` to `earlier_11`). This grants the rival a retrospective choice of penalty.
3. Four [previous families](protocol.md) with 48 proposals each, four retained, best mechanical member, weighted mean and hybrid with learned correction and length projection. Include four variants each of the preload and revised families. Keep the old grip frame via predicted released points, subtract a stationary prediction, extend the translated grip from marker 0 to $a+1$ and reset lengths, or combine extension and subtraction. All restore the three imposed points. Extra grip points are computed from the start and predicted translations only.
4. Thirty incremental controls. Use inverse-length harmonic interpolation of driver increments alone and with four ridge corrections, each in laboratory axes about the grip center or a moving three-dimensional chord frame. Correct using relative stretch, alternative regularization, absolute moves, or added history and orientation. For each report the unprojected control, a five-step projection toward calibrated lengths, and a five-step projection toward the current starting lengths. Reinterpret the three marker paths on the eight calibration recordings as proxy inputs for these, the delay fit and the temporal net. These proxies contain foreknown calibration movements, not actual new experimental grasps.

The **additional full-pose controls** include a 12-setting grid refreshing only lengths, a second refreshing only $q$, four alternate arm rules (translate, local shortest rotation, transport from the left, or with full right closure), hinge penalty zero, 96 iterations, and the two extreme rolls. Also test linear and quadratic Taylor maps about the loaded start using 72 fixed relative grip perturbations of 0.1 mm and exact common translation. A further residual fit on eight end-grasp proxy trials regresses the error of `loaded` on relative deformation and differences at 2, 5, 12, 30 and 60 ticks, using every third suffix frame, ridge 10, a 5 mm scale floor and clipping at five scales. Compare both raw and projected output. The correction does not feed later estimates. Changing preferred lengths also changes the normalized step sizes in all three objective terms. The reference comparison tests joint initialization and cannot isolate a physical rest-length change. These are ablations and extensions of the candidate. They remain visible even if they beat it. A successful comparison to the primary pool alone cannot establish that every change was needed, or that an adaptive graph beats a fixed one.

### Separate starting-visibility test

Hide the trunk vertex at index floor(trunk count / 2), i.e. 6, in **both** starting frames. Set both XYZ vectors to zero and visibility to false before inference. Condition the same loaded predictor on five alternatives. Use the adjacent midpoint, a single-pose Gaussian in grip coordinates, that prior in anatomical end coordinates, a paired Gaussian, or the mean forecast of 12 equally weighted paired starts. Preserve the observed entries.

For the paired model, center and yaw-align on material endpoints in each pose. Stack consecutive pairs starting every fifth sample within each end-grasp calibration trial. Include the reversals. Use the sample covariance plus $10^{-6}\,\mathrm{m}^2 I$ and independent 2 mm coordinate SD for visible entries. Condition and rotate the six missing coordinates back to world space. If the resulting mean and covariance are $\mu,C$ with eigenpairs $(\lambda_i,v_i)$, the twelve hypotheses $\mu\pm\sqrt{6\lambda_i}v_i$ reproduce both moments. This is the [spherical-radial cubature rule](https://doi.org/10.1109/TAC.2009.2019800). Its mean need not satisfy nonlinear constraints. Report the quadratic error in units of conditional covariance, which need not be calibrated.

One separate budget adds **one scalar for the entire sequence** from sample 1 at the same hidden point. Use either one of the three laboratory axes or the unit vector $v$ maximizing

$$
\frac{\|C_{:,1}v\|^2}{v^\mathsf{T}C_{11}v+0.002^2},
$$

where block 1 comprises the last three coordinates. Whiten and solve the generalized eigenproblem. The expression is the trace saved by a rank-one Gaussian update under the assumed model. The criterion targets both hidden positions, not response error. Supply only the dot product of $v$ and the archived position. The reading is a simulated query to recorded data, with no new noise added. Feasibility of placing such a physical sensor is untested. No full-start response may answer the missing-coordinate experiment.

## Outcomes and verdicts

Use distances in millimetres. First average Euclidean errors over points and the 498-step suffix, then over clips of each specimen and finally over the two specimens equally. Primary vertices are free indices **strictly greater than $a+1$**. This omits the short tail and the first span beyond the grip. Report all-free, downstream, both side tips, short tail, first and last 100 downstream samples and worst point error separately. Measure vector error of 100 ms displacements over all 488 matching suffix pairs. Downstream edge error uses the difference of endpoint errors where both endpoints qualify. Full edge error and absolute length error use spans with at least one free endpoint. Report the maximum absolute fractional change in length along the active trunk and the average direction discrepancy at the measured/free boundary. The diagnostic table separates the imposed terminal span from those with a predicted endpoint. Direction is a response proxy. No measured contact or force label exists.

Retain [the original station](../benchmarks/metrics.py) at the last branch tip. Report actual miss in excess of the closest recorded approach for an offline choice from a supplied driver path and an online first predicted entry within 70 mm, falling back to the last sample. Both begin at tick 50. No planning improvement is required for a position claim. A [separate scheduling experiment](roll.md) seals both responses to one binary query before scoring. Its planning label is never passed to any trajectory method.

In each verdict select the comparator with minimum balanced mean on its named metric, breaking ties by method name. Require strict gains on **both specimens and at least four of five acquisition groups** against that same rival, the absolute and relative margins below, and zero failures for every contributing method. For motion comparisons disallow increases exceeding 0.25 mm in downstream 100 ms error or 0.50 mm in downstream edge error. Report paired specimen differences, the best competitor separately per specimen, and leave-one-acquisition-out effects reselecting the rival. With only two familiar specimens, report all effects and ranges. No clip-level significance test or population interval.

| Status | Candidate and rival pool | Metric | Minimum gain |
|---|---|---|---|
| Primary transfer | Loaded against 69 above | Downstream position | 3 mm and 15% |
| Reference ablation | Loaded against all 36 earlier and partial refresh fits | Downstream position | 3 mm and 15% |
| Local approximation | Loaded against linear and quadratic maps | Downstream position | 1 mm and 10% |
| Arm rule | Loaded against four transfer rules | Both tip positions | 2 mm and 10% |
| Hybrid | Projected residual against loaded | Downstream position | 1 mm and 10% |
| Completion | Paired against midpoint and the two independent priors | Hidden initial point, two poses | 2 mm and 10% |
| One coordinate | Proposed axis against the best fixed axis | Hidden initial point, two poses | 1 mm and 10% |

The last two do not require motion safeguards. Every score includes the hidden location during the suffix. Each failed reconstruction, forbidden overlap or unstable method incurs 1,000 on every numeric loss, including angle and strain as sentinel values. A missing row, malformed input, changed reference, unexpected exception, prefix mismatch or nonconforming method stops the study. Preserve any interruption and document any corrective change before resuming.

## Reproduce

Use Python 3.12, NumPy 2.3.5, PyTorch for the neural stage, Git, Make and C++17. Check [data terms](audit.md) first. A rehearsal on the 30 development motions is available via `python3 -m scripts.regrasp_check --out work/practice --all-previous` after acquisition of the pinned DEFT tree. The rehearsal substitutes an incompatible manifest, tests a damaged prediction and cannot produce an accepted study seal.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
make
make -f native/beam.mk
python3 -m experiments.regrasp.run prepare
python3 -m experiments.regrasp.run predict
python3 -m experiments.regrasp.run neural
python3 -m experiments.regrasp.run score --report work/regrasp-report
```

Keep inputs, response files, predictions and fitted coefficients private in `work/`. Publish the code, hashes, timing and aggregate and per-motion error statistics only.
