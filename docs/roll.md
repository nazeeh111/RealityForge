# One question before a photograph

A hidden roll can move a harness tip while leaving the trunk and the measured grips unchanged. In the [additional grip test](regrasp.md), can one early comparison help choose a time to photograph the last tip near a target? This is a separate planning experiment. It has its own evidence budget. It does not feed the response predictors.

Use an offline supplied sequence of the three imposed paths and the two starting poses. Complete the nominal `loaded` response using only the current and past driver for each prediction. **Only the scheduling step** sees the full predicted path before selecting a time. An unannounced future action is outside this task. Aim at the [original station](../benchmarks/metrics.py), 100 mm horizontally left of the sample-1 grip chord and 40 mm below the sample-1 tip, relative to the tip. The camera can trigger at any sample $50,\ldots,499$. A one-bit policy can receive just one comparison at sample 49. Treat the comparison as available by sample 50. The archival data permit a software test. No physical sensor, delay, force or camera performance is established.

## Why a binary test can help

Assume an unknown **constant** extra axial roll $\phi\in[-h,h]$ for the chosen side branch from sample 49 onwards. Use $h=20^\circ$. The trunk is identical in all models. At time $i$ let $w_i$ be its unit centered tangent at the branch root. Resolve the nominal tip offset from its root into an axial piece and a perpendicular component $r_i$. Set $s_i=w_i\times r_i$ and let $z_i$ be the root plus axial piece minus the camera target. Use millimetres. The squared miss from rolling that offset is

$$
 f_i(\phi)=\|z_i+r_i\cos\phi+s_i\sin\phi\|^2
          = c_i+a_i\cos\phi+b_i\sin\phi,
$$

with $c_i=\|z_i\|^2+\|r_i\|^2$, $a_i=2z_i^\top r_i$, $b_i=2z_i^\top s_i$. Only one roll is allowed throughout the forecast. It would be wrong to give the chosen time and the best alternative different rolls.

For an interval $I$ the maximum excess squared miss for time $i$ is

$$
 R_i(I)=\max_{\phi\in I} \left(f_i(\phi)-\min_j f_j(\phi)\right)
       =\max_j\max_{\phi\in I}\left(f_i(\phi)-f_j(\phi)\right).
$$

The exchange is a maximum over the same product set. Evaluate each pair at the interval ends and, if inside, the peak at $\operatorname{atan2}(b_i-b_j,a_i-a_j)$. Constant differences need only endpoints. For $I\subset(-\pi/2,\pi/2)$ no other peak can occur. Minimize over $i$, choosing the first in a tie. This gives $V(I)=\min_i R_i(I)$. It is monotone under inclusion. These formulas are exact for the stated finite decision, up to floating-point arithmetic. No angle grid enters the optimizer.

Let $r=\|s_{49}\|$. Query the sign of whether the displacement from the predicted tip in direction $s_{49}/r$ exceeds threshold $q$. Under the assumed motion, that scalar is $r\sin\phi$ plus additive error bounded by $\epsilon=3$ mm. This bound is an assumption. If $L=r\sin h\leq\epsilon$, use the no-query guard. Otherwise choose $q\in[-L+\epsilon,L-\epsilon]$. A threshold outside this range leaves one answer with the full uncertainty set. The two conservative intervals are

$$
 I_-=[-h,\arcsin((q+\epsilon)/r)],\qquad
 I_+=[\arcsin((q-\epsilon)/r),h].
$$

Equality maps to low. The high set uses its closure, preserving the supremum. Minimize $\max(V(I_-),V(I_+))$. The low term increases weakly with $q$ and the high term decreases weakly. At the left bound the high term covers all rolls, while at the right bound the low term covers all rolls. Bisect for 20 steps and retain the best visited threshold, including zero. Skip the optimized reading if the guaranteed bound does not strictly improve. Report an absolute upper bound on the suboptimality of this search in squared millimetres,

$$
 2\max_i\sqrt{a_i^2+b_i^2}\, \frac{W}{r\cos h},
$$

where $W=2(L-\epsilon)/2^{20}$ is the final bracket width. Each pairwise angle derivative is bounded by the numerator factor. The endpoint derivative with respect to threshold is at most $1/(r\cos h)$. Taking maxima over the interval and minima over times preserves the Lipschitz bound. One evaluated midpoint lies at the final bracket boundary. These are conditional guarantees. Errors of the simulated trunk, changing roll, bending arms and sensing error outside the assumed interval can all invalidate them.

## Separate decision made in advance

Seal all time choices, axis, threshold and fallback with the full-start forecast before any outcomes are opened. For scoring, reconstruct the policy from its inputs and require an exact match. Only then reduce the archived tip at sample 49 to a bit for each separately simulated query. No additive noise is injected. Earlier responses at all other times are unavailable. The policy is a lookup using one Boolean and cannot revise the forecast. Compare four methods on the same 74 motions.

| Method | Additional observation | Choice |
|---|---|---|
| Nominal | None | Minimum squared miss for zero roll |
| Guard | None | Minimum worst excess squared miss over all rolls |
| Sign | At most one bit | Same minimax decision after a zero-threshold query |
| Optimized | At most one bit | Minimax decision after threshold search or guard fallback |

Report actual distance regret in mm, actual squared-distance regret in mm², conditional model bounds on the latter, and how often actual squared regret exceeds its bound by more than $10^{-7}$ mm². Count queries. Count bound violations only over available policies, with the number tested. Report the simple mean model bound over those successes separately from balanced regret. A lower bound on search quality is not a coverage statement about real measurements. An observed violation falsifies the combined restrictions for that motion up to numerical tolerance. A satisfied bound does not establish that the assumptions hold.

Require **optimized** to reduce balanced mean actual distance regret against the best of the other three in hindsight by 0.5 mm and 10%, win on both specimens and at least four of five named groups, have no increase in balanced mean actual squared regret, and have complete predictions on all motions. Use the same weighting and lexical tie rule as in [the primary experiment](regrasp.md). A missing loaded response costs 1,000 mm and 1,000,000 mm² for all four methods. A pass on the analytic objective alone never counts as an empirical win.

Minimax regret and query design have a long history, including [Boutilier et al.](https://doi.org/10.1016/j.artint.2006.02.003). The contribution examined here is a reduction for this roll ambiguity, its implementation and its paired test of simulated camera choices against recorded tip positions. We do not claim priority for robust decision making or for bisection.
