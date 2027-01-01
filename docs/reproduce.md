# Reproduce the cable experiments

Use a fresh clone on a local disk. From its root, start with a C++17 compiler, Make, Git and Python 3.11 or 3.12. No CUDA device is required. The core runs with NumPy. Install Pillow for PNG capture. The neural benchmark and optional upstream replays have additional requirements below. The recorded and simulated studies are separate experiments, each with a Git commit preceding its own evaluation.

| Evidence | Protocol | Pre-outcome revision |
|---|---|---|
| Four cables at 4 Hz | [Table models](board.md) and [video-only input](video.md). Seal both before either score | [05265c7](https://github.com/nazeeh111/RealityForge/commit/05265c7504cb529ce161e07511b1290ffdd1c271) |
| Extra support versus material fit | [Compression check](expansion.md) on fresh simulated cables | [8f3ba1d](https://github.com/nazeeh111/RealityForge/commit/8f3ba1df1c41532e5cfb588a40ec4a0989117ae6) |
| Common sensor zero | [Two reset measurements with an uncertain offset](offset-test.md) | [d49ce8f](https://github.com/nazeeh111/RealityForge/commit/d49ce8f956682b1f0bde02cd6e5974c68c150fc8) |
| Two possible rail positions | [One-sided history and measurements shared across predictors](sides.md) | [cfcd187](https://github.com/nazeeh111/RealityForge/commit/cfcd187f096a4b8aa64847c2589b06165b65e02b) |
| Shorter simulated actions | [End-link clearance, motion and the price of a measurement](clearance.md) | [0066439](https://github.com/nazeeh111/RealityForge/commit/00664391a7dd97032abb3f5b08daab3774770b9d) |
| New simulated cables | [Hidden supports, one reading and two drive conventions](touch.md). Commit both response branches first | [9eb83af](https://github.com/nazeeh111/RealityForge/commit/9eb83af6bb5cc28d57547a1de6d7ee8798e19a19) |
| 100 Hz motion capture | [Specimens, adaptation, trials and decision](protocol.md) | [9a943c5](https://github.com/nazeeh111/RealityForge/commit/9a943c5d43c621afa1f03bb57a0f00f099342af6) |
| 30 Hz markerless estimates | [Endpoint transfer](markerless.md) | [8566e68](https://github.com/nazeeh111/RealityForge/commit/8566e683e4a6d39acdb1f5a8d63339dd812a212f) |
| MuJoCo interventions | [Contact and one-bit decisions](fixture.md) | [68f5739](https://github.com/nazeeh111/RealityForge/commit/68f5739a488f374edbb63df763a04e815aa5c953) |
| Reserved wire actions | [Endpoint repeat](replication.md) | [2cb5838](https://github.com/nazeeh111/RealityForge/commit/2cb583836e967086b26ed9eb2d26f6091b790a5f) |

The [branched sensor comparison](branches.md) was locked at [6ce8fe2](https://github.com/nazeeh111/RealityForge/commit/6ce8fe2efc742a203fe87382b1a125f261abbae9). See the [observer workflow](observer.md) and [failure analysis](../results/branches/README.md). The [single-camera depth check](depth.md) was locked separately at [0c77c7e](https://github.com/nazeeh111/RealityForge/commit/0c77c7e296b833418d503ac86901070b80d69c6b). Its [planning extension](shape-planning.md) uses two reconstructed poses and no recorded motion.

The [additional grip test](regrasp.md) was frozen at [69cba35](https://github.com/nazeeh111/RealityForge/commit/69cba352d87ded0649922da0efce6cd4dff51473). Use the [individual replay](loaded.md) for a CPU workflow with a concealed starting point, a [conditional camera decision](roll.md) and an editable loaded shape. The full study needs PyTorch. The [pre-outcome review](regrasp-review.md) explains the signed comparisons and failure costs.

For a check without downloading external data, run `python3 -m scripts.check_tables`. It checks the sixteen studies’ method locks, row inventories and numerical decisions against the published tables. Rechecking raw observations and predictions requires the experiments below.

The [one-channel study](sweep.md) uses [revision e4894ef](https://github.com/nazeeh111/RealityForge/commit/e4894ef3c97bf9c9e6331708c1582af712068fa4). The roster for the additional motions used file metadata. Their coordinate arrays were decoded only after the lock was published. The same eleven physical specimens were studied previously. For the short reproduction run `python3 -m scripts.one_scan`. For the [streaming receiver](cycle.md) also run `make -f native/stream.mk` before `make test`.

The [force and moment study](tendon.md) uses a different instrument. The [freeze](https://github.com/nazeeh111/RealityForge/commit/9040c6e50f02f0e63228724e91002c8c016caea0) preceded all target requests. Use the [corrected source reader](tendon-review.md) in the current checkout. See the [bench results](../results/tendon) for calibration budgets and force prediction limits.

For [arrival times and interruptions](delivery.md), run `python3 -m scripts.one_scan --with-gaps --run work/cycle-arrivals` and use **Model → Try a sensor outage**. For the exploratory comparison on all motion-capture specimens use [the delivery audit](../results/exploratory/delivery). No new physical recordings are claimed.

## One real forecast

Use `python3 -m scripts.real_lab` after setup for a private standalone example on the DLO2 trajectory. It calls the smoke procedure, then reopens the raw source, verifies the recorded positions against the masked input, recomputes the score and trigger, compares four truncated replays, and checks the output CSV. Use a fresh `--run work/new-name` if inputs or code have changed. The following commands show the separate low-level steps.

```sh
git clone https://github.com/nazeeh111/RealityForge.git
cd RealityForge
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
make
make -f native/experimental.mk
make test
python3 -m benchmarks.run smoke --run work/smoke
python3 -m forge.lab study work/smoke --out work/recording.json
python3 -m forge.lab replay work/smoke/quick/DLO2/000.world.json --out work/forecast.csv
```

Open `RealityForge.html`, select **Open** and choose `work/recording.json`. The held-out DLO2 clip 000 should score about 15.0665 mm. The scheduled frame is 72 and its extra distance is about 1.6965 mm. Expect small floating-point differences across compilers and numerical libraries. A run directory belongs to one split. Reusing a completed run validates its receipts. Use a different directory to repeat an experiment independently. The CSV and session writers use exclusive creation, so choose new output names on a repeat.

The smoke test uses the same roster and primary method as the main study. It only forecasts and scores the first clip. It also prepares the object's other inputs for consistency checks. All external material stays in `work/`. Check the [release audit](audit.md) before fetching. Do not give arbitrary pickles or checkpoints to the training adapters. User data use CSV, PNG or JSON.

## Matched recorded test

Allow several GB for source checkouts and results. Use the same numerical environment throughout the native run. Development data may be used to design a **new** experiment before collecting its own targets. Public results here are known. Re-running the split constitutes reproduction, not a new blind test.

```sh
python3 -m benchmarks.run fetch
python3 -m benchmarks.run prepare --lane dev --objects BDLO2 --run work/dev
python3 -m benchmarks.check_causality work/dev
python3 -m benchmarks.transfer work/rebuilt-prior.json
python3 -m benchmarks.run prepare --lane test --run work/full
python3 -m benchmarks.run predict --lane test --run work/full --portable
```

The proposal prior in `benchmarks/prior.json` was fitted to the four development objects. The rebuild command writes a separate copy for inspection. The predictor uses the committed one. Test stages check the [locked implementation](../benchmarks/lock.json). Do not add any Python files in `benchmarks/` when reproducing it. `--portable` retains all 169 numerical worlds for paired playback. Use a different run folder if your earlier prediction omitted this flag.

For the complete decision use PyTorch, tested here on the CPU. The temporal convolution trains from scratch without downloading a model. An installation with the required PyTorch build can use a separate interpreter pointed at this same checkout. The example assumes it is accessible as `python3`.

```sh
python3 -m pip install torch
python3 -m scripts.prefix_checks tcn --run work/dev
python3 -m benchmarks.run neural --lane test --run work/full
python3 -m benchmarks.run score --lane test --run work/full --include neural
python3 -m forge.lab study work/full --object BDLO3 --clip 029 --out work/middle.json
```

The last example is a hard changed-grasp case. The standard output path for a scored run is `work/full/scores`. For a numerical comparison without the neural model, omit `--include neural` and skip its two commands. That subset cannot establish a pass against every prespecified rival. To reproduce the complete tables including the separately trained DEFT reference, use the optional steps below.

## Optional upstream replays

Use an isolated Python 3.12 environment with PyTorch and SciPy. The reference scripts execute code from verified upstream revisions. Review the pinned code and use a disposable environment with no sensitive material. The authors' own environments remain documented with [DEFORM](https://github.com/roahmlab/DEFORM/blob/b73b8b8ecc033caefa693fab7898741d4e6dbeff/requirements.txt) and [DEFT](https://github.com/roahmlab/DEFT/blob/fe66a24058fc3e7ae8bf7a95a89a547775bea620/environment.yml). This narrower path was used to avoid compiling GPU operators, optional visualization and robotics packages. Missing sparse Cholesky support in Theseus is expected on this path. Both adapters use its dense solver.

```sh
python3 -m pip install torch scipy tqdm packaging jinja2 requests psutil fsspec pyparsing scikit-learn
python3 -m scripts.upstream deft deform
sources=$(python3 -m scripts.upstream deft deform --check --paths)
export PYTHONPATH="$PWD:$sources"
export PYTHONDONTWRITEBYTECODE=1
python3 -m scripts.prefix_checks deft --run work/dev
for specimen in BDLO1 BDLO3 BDLO5 BDLO6
do
  python3 -m benchmarks.run reference --minimal --lane test --run work/full --objects "$specimen"
  python3 -m benchmarks.run solo --minimal --lane test --run work/full --objects "$specimen"
done
python3 -m benchmarks.run score --lane test --run work/full --include neural reference
```

The setup fetches [Theseus 0.2.3](https://github.com/facebookresearch/theseus/tree/c8583de41824613fb135ee9bad0e930ded6be404) with its torchlie source, the rotation functions and data types from [PyTorch3D 0.7.7](https://github.com/facebookresearch/pytorch3d/tree/89653419d0973396f3eff1a381ba09a07fffc2ed), and [PyTorch Geometric 2.4.0](https://github.com/pyg-team/pytorch_geometric/tree/f97f3e1aa31fc6ed18ad7cdf7c137856b097e61c) for the optional DEFORM run. No external source is vendored. The DEFT adapter skips unused plotting, serialized dataset loaders, URDF and Numba functions. It runs the original tensor predictor on two poses and imposed positions in one batch per layout. The isolated replay checks the first sequence per batch. Model initialization and checkpoint loading use more information than the matched methods. See [the differences](audit.md).

The additional straight-cable test below was designed after looking at the main outcomes. It zeros the random graph readout in the absence of trained DEFORM weights. Its calibrated correction is local to this project.

```sh
python3 -m scripts.deform_reference check
python3 -m scripts.deform_reference predict --run work/full
python3 -m scripts.deform_reference score --run work/full --out work/deform-extra.json
```

## Simulation and numerical diagnostics

```sh
python3 -m benchmarks.probes work/development.json
python3 -m benchmarks.stress work/invalid-radius.json
python3 -m scripts.stress_corrected work/corrected-friction.json
python3 -m scripts.held_check
```

The second command preserves the original coding error for audit. It writes random values intended for friction into the radius. Its output is invalid for the proposed test. The next command holds bead radius at 4 mm and changes friction, with the same random draws. It is exploratory. The fourth regenerates the synthetic equilibrium sweep at `results/simulation/held.json`. No recorded data are used here. Follow the [fixture protocol](fixture.md) for interventions in the other physics engine and the [endpoint protocol](markerless.md) for the second set of observations.

## Reserved wire actions

Complete the [markerless experiment](markerless.md) first. Preserve the training heads and the sparse checkout. The [reserved protocol](replication.md) fixes its own candidate based on the earlier ranking. The original score command in that immutable protocol stops while writing a NumPy rank. Use this sequence including the [output-only correction](../results/replication/README.md#scorer-correction).

```sh
python3 -m scripts.replication prepare
python3 -m scripts.replication predict --jobs 3
python3 -m scripts.score_replication
python3 -m forge.endpoint_lab --run work/markerless --key rope-000-000 --out work/rope.json
python3 -m forge.endpoint_lab --run work/replication --key repeat-001-001 --out work/wire.json
node tests/import.cjs work/rope.json work/wire.json
```

The corrected report goes into `work/replication/checked-scores`. The last three commands compare portable reconstructions with sealed forecasts, then test the browser computation directly using Node. They need no network access once the data are local.

After the full recorded and fixture runs, regenerate the [exploratory analysis](../results/exploratory/diagnostics.json) with `python3 -m scripts.diagnostics --recorded work/full --fixture work/fixture --out work/diagnostics.json`. This decomposition uses scored outcomes to explain errors. It cannot be used to make fresh forecasts on those outcomes.

## Reading the tables

- `sequences.csv` reports every trajectory-method pair. `objects.csv` averages the clips within a specimen and grip type. `averages.csv` gives equal weight to contributing specimens. The DEFT reference covers only the branched subset.
- `mm` is mean Euclidean position error. `rmse_mm` takes the square root of mean squared 3D error. `edge_mm` measures changes in segment vectors. `length_mm` compares scalar link lengths. `response_mm` measures error in motion over 100 ms. `boundary_deg` is a free-side angle at a known imposed point.
- `trigger_mm` measures excess distance from selecting a camera time after seeing a full predicted program. `online_mm` uses the first predicted hit and otherwise the last frame. A breach is a virtual crossing. The `coverage` field describes a calibrated mechanical spread, and `xz_iou` measures overlap in one schematic projection.
- `receipts.json` contains inputs, forecast hashes, costs and fitting information. `sources.json` records the source identities and overlap audit. `decision.json` contains the joint verdict, bootstrap interval and leave-one-out sensitivity. The separately calculated [analysis](../results/recorded/analysis.json) has additional descriptive intervals. The [per-clip table](../results/recorded/sequences.csv) can be examined without any downloads.

The [recording diagnosis](witness.md) and [hindsight study](../results/exploratory/blends) are strictly post-run checks. The first permits a constant shift of the comparison and bounds peak coordinate error. The second bounds mean position error without a shift.

## Web builds

Use the shipped HTML or serve the app locally with `python3 -m forge.serve`. For a private standalone session use `python3 scripts/bundle.py --session work/recording.json --out work/lab.html`. The public bundle is deterministic and uses synthetic data only. Do not distribute private session bundles.

```sh
node tests/kernel.cjs
node tests/controls.cjs
node tests/beam.cjs
node tests/import.cjs
node tests/observer.cjs
node tests/reach.cjs
node tests/scan.cjs
node tests/delivery.cjs
node tests/offset.cjs
node tests/challenge.cjs
node tests/witness.cjs
python3 -m forge.reach web/shape.json tests/fixtures/shape-check.json
node tests/bindings.cjs work/recording.json
node tests/kernel.cjs work/recording.json
```

The tests use Node with WebAssembly and structured cloning. To regenerate the scene preview use `node tests/view.cjs` with the optional `@napi-rs/canvas` package available. A C++ WebAssembly rebuild requires Clang with the wasm32 backend and wasm-ld. The native and browser planning kernels can be rebuilt with Blood 0.0.25, Clang and wasm-ld.

```sh
make wasm WASM_CXX=clang++
make -f native/experimental.mk wasm WASM_CXX=clang++
make -f native/beam.mk wasm WASM_CXX=clang++
make -f native/banks.mk wasm WASM_CXX=clang++
make -f native/witness.mk wasm WASM_CXX=clang++
make plan BLOOD=/absolute/path/to/blood WASM_CC=clang WASM_LD=wasm-ld
python3 scripts/bundle.py
make test
node tests/controls.cjs
node tests/beam.cjs
```

The native Blood parity test skips when its optional library is absent. The web tests execute the distributed Blood and C++ binaries. Changes to the numerical methods after these public evaluations require a new protocol and fresh evidence.
