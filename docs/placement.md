# Should I measure before moving this cable?

The [cable table](https://raw.githubusercontent.com/nazeeh111/RealityForge/main/CableTable.html) answers a small planning question. Given several possible responses to the same grips, which point and ruler direction would help most in choosing a move? The answer depends on your target. A reading can separate two very different shapes yet have no value if both need the same move.

## Try two targets

1. Open the saved file and select **Try symmetric compression**. Pause at **6.50 s**, tick 26. Two bends fit the same grip motion.
2. Open **Place a point…**. Use P8, move end 15, keep the 90 mm limit and choose **Worst target miss**. Type X = 280 and Y = 0, then **Set target**. Alternatively click the map to place the target.
3. With a total reading error of ±4 mm, the worst predicted miss is **87.3 mm** if you move immediately and **76.9 mm** if you take the suggested reading first and then choose. The second number includes even the most inconvenient supported answer. You still have to get the answer.
4. Select **Try simulated reading** to use the first model’s prediction of +138.84 mm, or enter a signed offset of 500 mm to see a mismatch. The app withholds a move on a mismatch. Clear the reading to go back to the decision without it.
5. Try (290, 28). Now even perfect identification leaves one model unable to do better than **101.4 mm**. Select **Worst avoidable miss**. A reading can cut the maximum penalty from **14.2 to 0.0 mm**. The absolute miss can still be large.
6. **Preview move** switches to one example that attains the worst selected objective. Scrub through the two added seconds. **Back to experiment** restores the original. Opening another experiment replaces the in-memory return point.

![The cable alternatives bow either way. A purple measurement axis passes through the space between them. The gold cross is the requested target.](placement.png)

*Rendered directly by the map drawing code. Gray curves are possible current shapes. The teal curve is one possible future. Teal dots show target-point destinations under the chosen action. All values in this example come from simulation.*

## Use an actual observation

For a [single-cable movie](table.md) with visible marks, **Mark on film** lets you click the requested material point in the current frame. A click counts as one scalar reading. Only the component along the ruler enters the decision. A tracked recording may offer **Use tracked point**. Either choice uses the current observation retrospectively. Neither records what would have happened under the proposed move.

For a separate instrument, use **Exact ruler setup**. With measured position $p$, ruler center $o$ and unit direction $u$, enter $u^\top(p-o)$ in mm. Positive points toward + on the map. Include localization, timing, axis alignment, calibration and rounding in the error bound. The angle and center in the short instruction are approximate. Use the full values or include their rounding error. Mark the cable before recording if its point identities would be ambiguous. Skip readings at hidden crossings.

A synthetic reference or a trial reading from the first model is labeled as simulated. Saved decisions distinguish both from a manual entry, tracked reference or film click.

The planner assumes the starting poses, observed grip history, cable identity and planar scale are right. It considers one lead at a time, both bend directions, the editable law and a fixed 24-setting grid, removing duplicate laws. It makes no use of relative model weights, image-fit rankings or learned corrections. Models with the same current shape can still have different sliding histories. A consumed reading filters the models for this decision only. An apparently compatible answer cannot prove that any of them is physically correct.

The other end and both grip angles stay fixed. There are 25 choices, comprising hold and two radii along 12 directions, each over eight 0.25 s steps with cubic easing. The [native solver](../native/option.cpp) copies all state variables at the selected time before applying each alternative. It cannot predict lift, obstacle contact, slipping out of a grip, robot reach or force limits. Hold can still allow relaxation. Excessive stretch or a mismatch is reason to inspect the model and capture. No commands go to hardware.

## What the bounds mean

Let $D_{ma}$ be the simulated final distance to the target for response $m$ and action $a$. Select either $L_{ma}=D_{ma}$ or the avoidable part $L_{ma}=D_{ma}-\min_b D_{mb}$. The second compares only these same 25 moves. For a set of still possible responses $S$, the best worst loss is

$$
V(S)=\min_a\max_{m\in S} L_{ma}.
$$

For a possible observation site $j$, candidate $m$ predicts a signed reading $z_m=u^\top(p_{mj}-o)$. With total error at most $r$, each model permits an interval $[z_m-r,z_m+r]$. At reading $v$ let $S(v)$ contain all models whose interval contains it. The design problem is

$$
\min_{j,\,\|u\|=1}\ \max_{v:\ S(v)\ne\varnothing} V(S(v)).
$$

The discrete search in [choice.js](../web/table/choice.js) covers 14 interior points and a continuous choice of axis. For fixed direction, every compatible set survives at its largest lower interval endpoint. Adding responses cannot reduce $V$, so checking these endpoints suffices. Between directions where $|u^\top(p_{ij}-p_{kj})|=2r$, the intersecting pairs are constant. Every pairwise intersecting collection of closed intervals has a common point. Thus the possible maximal sets stay constant inside each angular cell. At a boundary the closed intervals retain earlier intersections and may gain more. Testing a midpoint per open cell suffices in exact arithmetic. If several designs tie the search favors wider cells. It skips the reading entirely when it cannot lower worst loss.

Implementation limits include floating point, a guard of $10^{-8}$ mm added to each half-width in both search and response, and skipped angular gaps of at most $10^{-12}$ radians. A tie or a nearly singular bending branch can be sensitive to arithmetic. The browser checks the applied loss against its design bound. The numerical bounds concern this finite model set and action menu. No physical coverage probability follows.

## Audit a private decision

**Save decision** records inputs through the selected time, alternatives, target, action grid and observation. For a compatible set it includes the selected action and a portable [planar simulator program](elastica.md). It excludes photographs, later commands and later observations. Keep the file private.

```sh
make -f native/buckle.mk buckle
make -f native/option.mk option
python3 -m forge.placement work/placement.private.json --out work/preview.json
```

Save the browser file at the indicated path first. Choose a new output name. For a mismatch omit `--out`. Open the checked program in the cable table. A [second implementation](../forge/placement.py) reconstructs the control grid and simulations, searches directions independently and checks the before-reading action, an adverse reading, the compatible set, both loss measures and the full selected trajectory. It allows 0.001 mm numerical disagreement for the objectives. It cannot authenticate the measurements or the user's chosen assumptions.

To run the mathematical and numerical tests, use `python3 -m unittest discover -s tests -p test_placement.py` with NumPy and Node.js. The [JavaScript test](../tests/choice.cjs) compares against direct subset enumeration, rotates the positions, checks interval endpoints and includes a narrow feasible sector. The [Python tests](../tests/test_placement.py) compare saved state against independent full histories for all three friction laws and reject contradictory decisions. Build the embedded module with `make -f native/option.mk wasm WASM_CXX=clang++` using a compiler with the WebAssembly target and linker. Rebuild the app with `python3 -m scripts.table_lab --build`.
