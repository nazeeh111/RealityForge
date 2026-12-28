# Inferring a hidden support

The cable may appear to bend because it is stiff, because the grip fixes its tangent or because it is resting against a surface. This experiment compares free space, one horizontal plane and one sphere. It needs **surveyed possible fixture geometry**. It cannot reconstruct arbitrary obstacles from a video.

In the offline lab, open **Investigate a hidden support**. The six alternatives have already been fitted on three different movements. P6 is a free interior landmark. Try **Compare hypotheses** and select a sphere, a plane, then free space. At a single member's predicted contact frame the viewer highlights the active constraint. In the weighted view the fixture stays hidden because members disagree. By default each member keeps its own support when you change the action. **Override all supports** replaces those hypotheses with your settings for a new simulated intervention.

The hidden-support example comes from [MuJoCo](fixture.md), using a different mechanical model from the editor. The two leading calibration fits are 7.56 mm and 8.62 mm. The actual fixture in this simulation is a sphere. The weighted held-out gap is 11.63 mm. Looking at the answer or editing against the reference makes future comparisons on that run exploratory.

## Measure a fixture

Before predicting a new motion, record a stationary release, a mild approach toward the possible support and a lateral displacement. Stay within the established limits of the setup. Use [metric captures](capture.md). Preserve pose, coordinate system and sample period. Log fixtures relative to the same world origin. Here is the survey for the demonstration.

```json
{"plane_m":0.153,"center_m":[0,0,0.116],"ball_m":0.050,"radius_m":0.004,"friction":0.4}
```

The first value is the top of a horizontal plane. The center and ball radius specify a sphere. The effective cable radius and friction are assumptions. If the survey is wrong, even the best-scoring hypothesis can be physically wrong. A static pose above all supports often tells you little about their presence.

```sh
python3 -m forge.support work/tutorial/dip.json \
  --survey work/tutorial/survey.json \
  --calibrate work/tutorial/hold.json work/tutorial/press.json work/tutorial/left.json \
  --out work/identified.json
```

Open the result via **Open a local file**. For the supplied exercise, create these local inputs by running the development simulation in [the fixture protocol](fixture.md) and then `python3 -m scripts.fixture_example --out work/fixture.json --tutorial work/tutorial`. The built-in example needs no simulator installation.

The fitter ranks 18 candidates using calibration actions only. It reserves at least one slot for each possible support, then fills six slots by calibration error. It gives equal relative weight to losses within 1 mm of the best and decays weights exponentially beyond the band. The weights describe fit among the listed alternatives. They cannot be interpreted as posterior probabilities of particular materials. The study's top-four selection and this diversity-preserving display serve different purposes.

If **all fits exceed 15 mm**, check coordinate alignment and marker identity, then consider unknown loads, an unmodeled obstacle or slipping. The 15 mm indication is a heuristic. A low number does not certify the model either. Compare the predicted outcomes of a mild movement lateral to the suspected contact, or film with a camera perpendicular to the occluded separation. Reserve separate actions for validation. A release that changes the effective grip set inside a trial is available in simulation only.
