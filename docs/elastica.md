# A negative-curvature check with a known answer

Can two very different solutions explain the same end motion? For this **mathematical check only**, assume a weightless planar rod, fixed arc length, zero natural curvature, free tangent angles, no dissipation, no obstacles and two prescribed endpoint positions. Start straight and shorten slowly. The sign of the first bend cannot come from endpoint displacement alone. A deterministic optimizer started on the symmetry axis can stop at a stationary but unstable shape.

## Independent reference

Write the distance between pins as `r` times the length `L`. For the first half-wave of the planar elastica, let θ be the tangent angle relative to the chord. Parameterize by α between zero and π, and put

$$
\theta = 2\arcsin(k\cos\alpha),\qquad
F(a)=\int_0^a(1-k^2\cos^2 u)^{-1/2}du,\qquad
s/L=F(\alpha)/F(\pi).
$$

Here `s` is arc length and `k` sets amplitude. Integration of the tangent gives

$$
x/L=\frac{1}{F(\pi)}\int_0^\alpha\frac{1-2k^2\cos^2 u}{\sqrt{1-k^2\cos^2 u}}du,
\qquad y/L=\pm 2k\sin\alpha/F(\pi).
$$

Choose `k` so the end value of `x/L` is `r`. Both signs have unit-speed parameterization in arc length, zero curvature at each pin and identical bending energy. See [Yoshizawa, 2022](https://doi.org/10.3934/dcds.2021122) and [Miura and Yoshizawa, 2024](https://arxiv.org/abs/2209.05721) on the pinned problem. The [numerical reference](../experiments/elastica/curve.py) uses Gauss–Legendre quadrature, bisection in amplitude and Newton iteration in the arc coordinate. It never runs the discrete optimizer.

## Discrete search

The [separate C++ module](../native/buckle.cpp) first runs the same solver as the [table study](board.md). At the resulting angles compute the full second derivative of its incremental objective. Each span contributes a geometric stiffness term that can be negative. Radial drag adds a second correction when its weight changes with distance. Test the current state using the previous friction anchors, before updating them. Skip the curvature test at a wrap discontinuity or a slider yield point. A successful Cholesky factorization with a small diagonal shift ends the search at that increment.

On failure, use symmetric Jacobi rotations to find a direction and check its signed curvature against the original Hessian. When below −10⁻⁸, try both signs with the same previous state and a geometric progression of angle increments. Optimize from each improving seed. Accept only objectives at least 10⁻¹⁰ lower than the original. Flag two alternatives only when both lower the objective and their maximum vertex separation is at least 1 mm. Order the two solutions by their signed positions relative to the chord. Report their costs, gradient residual, signed curvature and separation. A failed search cannot certify a global minimum. Nonzero residuals can indicate incomplete convergence. Costs are dimensionless. A change to the optimization seed never changes the observed shape.

## Fixed numerical cases and criteria

The checks are deterministic manufactured examples. They are separate from all recordings and from the four-lead comparison. Use 20 steps of cubic easing after two straight starts. Test length 0.24, 0.60 or 1.15 m, direction 0, 0.61, 1.571 or 2.7 rad, and shortening 2, 12, 24, 40 or 55 percent. The rehearsal uses a different length, angle and load. Take 15 segments as the application case and repeat at 31 and 39. Set stretch penalty 500, 40 iterations, drag and both socket penalties zero. The interactive squeeze example uses the lab's default material, which has a different boundary condition.

Compare the unmodified solver, the two signed solutions and an inextensible control with tangent angles proportional to a half cosine and amplitude chosen for exact closure. Compute RMS Euclidean position error at all interior points over all increments. For the set of two solutions, compare each with its corresponding sign. Report the opposite sign as well. This sign-matched test does not predict the physical side. First require discovery of two descents by the halfway reading for all 60 base cases and maximum signed RMS error over either side at most 0.5% of length. Separately test 10% lower mean signed RMS error than the fitted cosine, and strictly smaller relative error at 39 segments for all 60.

Assume two equally probable sides persistent over a whole compression. At step 10 ask for one signed transverse reading at the vertex of largest predicted separation. Compare with the fixed floor midpoint and the first free vertex. For ideal Gaussian noise with standard deviation 2, 10 or 30 mm compute the probability of a wrong sign analytically. Combine it with the actual correct and incorrect discrete losses. Score mean distance after the reading, excluding all three possible query addresses regardless of the observed value. The triangle inequality gives a no-reading lower bound of half the mean distance between the exact mirrored curves at those points. At 10 mm test whether expected loss falls below half this bound. Test a 10% advantage over the fixed midpoint as a negative control. The exact transverse height is largest at the middle. When the correct side has smaller error, no other single vertex can beat a central measurement with this same Gaussian error. Also report minimum peak separation from the query through the end. A local split need not persist. No observations come from a camera and a failure of this fixed control to lose would limit any claim for active sensing.

```sh
make -f native/planar.mk planar
make -f native/buckle.mk buckle
python3 -m experiments.elastica.check check
```

## Independent checks

A separate AI mechanics review of the source before the full grid called for a per-side maximum and identification of the midpoint as an optimal negative control. Both are included above. For `n` equal segments and fractional shortening δ, a freely pinned straight rod has angular Hessian equal to the path graph Laplacian plus a uniform rank-one term and minus `500δ` times the identity at the chosen stretch parameter. The first nonconstant eigenvalue is `4 sin²(π / (2n)) − 500δ`. This and the independent finite differences in [the derivative tests](../tests/test_buckle.py) test the discrete mechanism separately from the [reference test](../tests/test_elastica.py).
