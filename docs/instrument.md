# Is a reading worth it?

The [3D laboratory](https://raw.githubusercontent.com/nazeeh111/RealityForge/main/RealityForge.html) can test whether the choice of a move really depends on one reading. A noisy sensor can sometimes look useful just because its noise flips a coin. The checker gives that coin, and every other lottery over moves, to the alternative that takes **no** measurement.

If you can take numerical readings after two separate resets, [compare two moves with a shared offset](paired-test.md). That calculation asks how much the models could still disagree. It does not charge for the measurements.

## Try it on the example harness

1. Open the saved file. Use the original example with default settings, select point **P5**, open **Plan**, keep the +95 mm target and select **Compare moves**. Choose **Is a reading worth it?**
2. With **Each model**, uniform noise ±6 mm, zero error ±2 mm and no test charge, **Lift** has a worst expected extra cost of 1.759 mm. A free lottery lowers this to 1.421 mm. The proposed test reaches 0.631 mm. These are costs above what the best move could do in each model. They do not mean that the cable will come within a millimetre of the target.
3. Use **Preview test** to see the pose at sample 161. Select **Undo** to return to the original, then compare again. After a reset, the test moves the first grip to the left. Read the absolute Z coordinate of P5 at 1.61 s. Above roughly 252.455 mm the plan selects **Move left**. At or below it selects **Lift**. Use the full displayed threshold or put the rounding error into the zero error budget.
4. **Try simulated reading** supplies 256.149 mm from the first active model. A numerical reading of 500 mm contradicts all active models, so the lab withholds a choice. Changing any setting clears the answer. The sim expects another reset before the chosen move.
5. Give the test and reset a cost equivalent to 1 mm. It now says **Skip the test**. You can also narrow the test to one available motion. The final choice still uses all listed moves.
6. **Save comparison** records the two starting poses, grip mask, tuned mechanical models, available actions, instrument assumptions, questions, risk comparison, both possible responses and any manual or simulated entry. Keep that file local. It excludes later observations and the original action history.

The target is the selected point's second position with an adjustable vertical offset. Each candidate action translates the selected grip from reset. The menu omits moves that fail a trunk-length check. A preview uses the original model weights. This rule chooses a move without claiming to identify material or contact properties. Learned trajectory corrections trained on other motions are switched off for the intervention.

## Assumptions you can change

- **Each model** protects against any single active model. **Each support** uses the current weights within each available support type and protects against any one type. **Loaded weights** treats the entire fitted distribution as known. Models with zero weight are excluded. No rule protects against an absent explanation.
- **Uniform noise** describes a random error between the stated limits. **Zero error** is one unknown constant instrument offset within its own limits. Include timing and alignment errors only if this error model is credible. A mistake in point identity or command tracking can invalidate the comparison.
- **Contact penalty** is the cost in mm for spending every scored sample in simulated plane or sphere contact. The solver checks every modeled point, including hidden ones. A flagged sample counts once even if several points touch. It gives no load magnitude. This penalty differs from the peak-force event in the [paired simulation study](touch.md).
- **Test + reset cost** is the amount of extra miss you would accept to avoid the experiment. The objective is the average 3D miss over the final 120 ms, or the available samples, plus the contact penalty times the fraction flagged. The price is charged once. Test clearance, travel, force, slip and repeatability remain unchecked. The lab issues no hardware commands.

**When to stop.** Check the units, reset poses and markers first. A coordinate outside every active interval blocks a move. A coordinate inside one interval can still be wrong. If the test itself might damage the cable or fixture, do not rely on this screen to approve it. A binary detector by itself cannot tell whether a magnitude was implausible.

## Check a private file

The following commands read the saved comparison and run the native C++ solver for every move and model. Save the comparison under the indicated name first.

```sh
make
make -f native/banks.mk banks
python3 -m forge.instrument work/instrument.json
python3 -m forge.instrument work/instrument.json --out work/chosen.world.json
```

Supply `--probe` to export the diagnostic action when one is recommended. A final move is available after an accepted reading or a skip decision. Open the resulting world in the 3D editor to vary geometry and material or use `python3 -m forge.lab replay work/chosen.world.json --out work/chosen.csv`. This checks the supplied models, actions and values. It cannot authenticate their provenance, the original menu, instrument settings or reading.

## Why the free lottery matters

Consider two models with equal readings. Move A costs 0 and 10 mm in the respective models. Move B costs 10 and 0 mm. Either fixed move has a 10 mm worst case. A fair coin gives a worst **expected** cost of 5 mm. An uninformative sensor at a central threshold can also give 5 mm just by randomizing. It should earn no fee. This [regression test](../tests/test_banks.py) was added after independent review.

Let $C_{ai}$ be the chosen cost for move $a$ in model $i$. Subtract each model's best cost to get $R_{ai}$. For each possible normalized set of weights $w_g$, form the expected regrets $M_{ga}=\sum_i w_{gi} R_{ai}$. The best fixed value is $\min_a\max_g M_{ga}$. The best free lottery has value

$$
B=\min_{p\in\Delta_A} \max_g(Mp)_g.
$$

The [native implementation](../native/banks.cpp) returns distributions $p$ over moves and $q$ over groups. The two independently checkable bounds $\min_a(q^T M)_a\le B\le\max_g(Mp)_g$ must agree to $10^{-6}$ mm. The editor never samples that lottery.

For proposed question $k$, predicted scalar coordinate $z_{ki}$ and threshold $t$, let $b$ be the zero offset and $u$ the uniform noise half-width. A positive answer has probability $P_i=\operatorname{clip}(1/2+(z_{ki}+b-t)/(2u),0,1)$. A fixed pair of moves $a,c$ then has worst expected extra cost

$$
\max_{g,\,|b|\le d}\sum_i w_{gi}[(1-P_i)R_{ai}+P_i R_{ci}].
$$

Search every diagnostic move, the selected point on each of three axes at 36%, 70% and 100% of the motion, and both moves after the answer. A fixed group's risk is piecewise linear in $t-b$ with knots $z_{ki}\pm u$. Its maximum over $[t-d,t+d]$ is at a window end or an enclosed knot. Between knots shifted by $\pm d$ the enclosed set stays fixed. Hence the objective is the maximum of straight lines and a constant. Test the endpoints and intersections of rising and falling lines. A constant lower bound can only flatten that minimum. Outside the outermost breakpoints the decision is fixed.

The application requires the one-bit cost plus price to fall below the free lottery's lower bound by more than $10^{-7}$ mm. Otherwise it retains the best **fixed** move. The lottery is a control and can be better than the retained fixed move. Only deterministic questions and answer rules are searched. The comparison uses floating point and gives an expectation conditional on the proposed worlds. It does not limit the error in a single trial. The [earlier benchmark](../results/touch) tested different rules and exposed failures under an unseen obstacle.

Rebuild the browser module with `make -f native/banks.mk wasm WASM_CXX=clang++` using a compiler with a WebAssembly target. Run `python3 scripts/bundle.py` and `node tests/banks.cjs`. The [Python interface](../forge/banks.py) also accepts arbitrary nonnegative cost arrays, up to 128 worlds, 12 groups, 12 moves and 256 scalar questions.
