"""No-track input boundary, clock failures, equal budgets and causal suffix."""

import subprocess
import unittest
from unittest.mock import patch

import numpy as np
from test_board import problem, short

from experiments.board import metrics, strip_score
from experiments.video import run, score
from forge import eye, movie, optical, strip, thread
from forge import film_model as fm
from forge.planar import Trial, solve
from forge.sources import ROOT


def plate(offset=0, *, rim=True):
    """Five synthetic compact dots and rectangular plates on a bright table."""
    image = np.full((1000, 1330), 220, np.uint8)
    points = np.asarray(((213, 483), (490, 121), (952, 212), (720, 563), (805, 807)))
    for x, y in points:
        x += offset
        if rim:
            image[y - 47 : y + 48, x - 81 : x + 82] = 22
            image[y - 41 : y + 42, x - 75 : x + 76] = 225
        dy, dx = np.ogrid[-10:11, -10:11]
        dot = (dx / 1.056) ** 2 + (dy / 0.6) ** 2 <= 6**2
        image[y - 10 : y + 11, x - 10 : x + 11][dot] = 3
    return image, points + np.array([offset, 0])


def curve():
    height, width = 225, 490
    x = np.arange(width)
    y = np.rint(130 - 72 * np.sin((x - 35) * np.pi / 414)).astype(int)
    a = np.abs(y - np.arange(height)[:, None])
    img = np.where(a < 3, 20, 230).astype(np.uint8)
    return img, y, np.array([[35, 130], [449, 130]])


class VideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name, targets in (("eye", ("eye", "trace")), ("planar", ("board",))):
            subprocess.run(
                ["make", "-f", f"native/{name}.mk", *targets],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )

    def test_known_layout_and_bare_dots(self):
        image, p = plate()
        q, _c, accept = eye.Tracker().feed(image)
        self.assertTrue(accept.all())
        np.testing.assert_allclose(q, p, rtol=0, atol=0.9)
        with self.assertRaises(ValueError):
            eye.Tracker().feed(plate(rim=False)[0])

    def test_rejected_layout_still_drains_and_validates_clock(self):
        gray = np.full((1000, 1330), 190, np.uint8)
        with self.assertRaises(movie.OpeningFailure) as err:
            movie.fixture_input(gray for _ in range(29))
        self.assertEqual(err.exception.frames, 29)

        def invalid():
            yield gray
            yield gray
            raise ValueError("wrong final timestamp")

        with self.assertRaisesRegex(ValueError, "wrong final timestamp"):
            movie.fixture_input(invalid())

    def test_image_suffix_cannot_change_positions_or_turns(self):
        clips = [plate(i)[0] for i in range(6)]
        a, b, frames = movie.fixture_input(clips[:4], samples=(2,))
        x, y, _ = movie.fixture_input(clips)
        self.assertEqual(set(frames), {0, 2})
        for short_tape, long_tape in ((a, x), (b, y)):
            for key in ("uv", "turns", "contrast", "ok", "rim", "border"):
                np.testing.assert_allclose(
                    short_tape[key], long_tape[key][:4], rtol=0, atol=1e-11
                )
        x["contrast"][1, 3] = 5.0
        x["border"][3, 2] = True
        alarm = run.fixture_errors(x, y, optical.SEED)
        self.assertTrue(alarm[1:, 3].all())
        self.assertTrue(alarm[3, 2])

    def test_two_tag_identity_ambiguity_and_occlusion(self):
        y, x = np.ogrid[:120, :248]
        a = np.full((120, 248, 4), 225, np.uint8)
        red = (x - 58) ** 2 + (y - 60) ** 2 <= 64
        a[red] = (218, 29, 16, 255)
        self.assertEqual(eye.pair(a)[1], 4)
        blue = (x - 191) ** 2 + (y - 71) ** 2 <= 64
        a[blue] = (22, 42, 225, 255)
        hits, code = eye.pair(a)
        self.assertEqual(code, 0)
        np.testing.assert_array_equal(hits[:, :2], [[58, 60], [191, 71]])
        a[(x - 183) ** 2 + (y - 27) ** 2 <= 64] = (218, 29, 16, 255)
        self.assertEqual(eye.pair(a)[1], 2)
        self.assertEqual(eye.pair(a, hits[:, :2])[1], 0)
        a[red] = 255
        self.assertEqual(eye.pair(a, hits[:, :2])[1], 2)
        with self.assertRaises(ValueError):
            eye.pair(a[:, :, 0])
        with self.assertRaises(ValueError):
            eye.pair(a, np.full((2, 2), np.nan))

    def test_template_free_path_and_one_click_at_a_fork(self):
        gray, y, ends = curve()
        first, info = thread.trace(gray, ends)
        np.testing.assert_array_equal(first[[0, 15]], ends)
        self.assertGreater(info[0], 430)
        self.assertLess(
            np.max(abs(first[:, 1] - y[np.rint(first[:, 0]).astype(int)])), 4.0
        )
        light, _ = thread.trace(255 - gray, ends, light=True)
        np.testing.assert_array_equal(first, light)
        # A short dark distractor joins both terminals. Force the upper arc.
        gray[128:133, :] = 10
        wrong, _ = thread.trace(gray, ends)
        correct, _ = thread.trace(gray, ends, waypoint=(242, 58))
        self.assertGreater(wrong[8, 1] - correct[8, 1], 56)
        with self.assertRaises(ValueError):
            thread.trace(gray, ends, waypoint=(-1, 220))
        with self.assertRaises(ValueError):
            thread.trace(gray, np.repeat(ends[:1], 2, axis=0))

    def test_reprojection_and_invalid_rays(self):
        p = np.array([[[0.03, 0.9], [0.82, 1.2]], [[0.04, 1.1], [0.3, 0.55]]])
        m = optical.SEED.copy()
        m[3:] = [[15, 3], [-7, -5], [3, 2]]
        np.testing.assert_allclose(
            eye.unproject(optical.design(p) @ m, m), p, rtol=0, atol=1e-11
        )
        image = np.full((1000, 1330), 160, np.uint8)
        image[:, 0] = 0
        poses = np.ones((1, 16, 4, 16, 2))
        poses[..., 0] = 0
        poses[..., 1] = np.arange(16) / 15
        m[0, 0] = 0
        cost = fm.evidence(poses, {i: image for i in fm.EXPOSURES}, m)
        np.testing.assert_array_equal(cost, np.full((1, 4), 14.0))

    def test_warm_calibration_budget_and_no_retrospective_fit(self):
        positions, a = problem(27)
        t = Trial.measured(positions, optical.rotations(a, 1))
        bank = fm.portfolio(t)
        self.assertEqual(len(bank), 72)
        # All eight configurations for each family recur at each stretch.
        for i, law in enumerate(fm.FAMILIES):
            self.assertEqual(len(fm.menu(law)), 8)
            np.testing.assert_array_equal(
                bank[48 + i * 8 + 5], solve(t, fm.menu(law, 200.0)[5])[0]
            )
        initial = {i: np.full((1000, 1330), 163, np.uint8) for i in fm.EXPOSURES}
        image = initial[3].copy()
        with patch("forge.strip.detect", return_value=np.array([-13.0])):
            neg, u = fm.calibrate(t, optical.SEED, initial, image)
        with patch("forge.strip.detect", return_value=np.array([13.0])):
            pos, v = fm.calibrate(t, optical.SEED, initial, image)
        self.assertEqual(set(pos), set(run.ADAPT))
        self.assertEqual(u["probes"][0]["site"], v["probes"][0]["site"])
        for key in pos:
            np.testing.assert_array_equal(pos[key][:17], neg["prior"][:17])
            if key not in ("fixed", "active"):
                np.testing.assert_array_equal(pos[key], neg[key])
        self.assertGreater(np.max(abs(neg["active"][17:] - pos["active"][17:])), 1e-5)
        with self.assertRaises(ValueError):
            fm.calibrate(t, optical.SEED, {0: image, **initial}, image)
        # Future boundary motion cannot change the result of the fit or probe.
        tc = Trial(t.start, t.ends[:21], t.angle[:21])
        with patch("forge.strip.detect", return_value=np.array([-13.0])):
            cut, q = fm.calibrate(tc, optical.SEED, initial, image)
        self.assertEqual(
            [a["site"] for a in q["probes"]], [a["site"] for a in u["probes"]]
        )
        for name, values in cut.items():
            np.testing.assert_allclose(values, neg[name][:21], rtol=0, atol=1e-10)

    def test_nonfinite_trial_and_collapsed_alternative(self):
        y, q = problem(28)
        y[:, :, 0] = y[:, :1, 0]
        t = Trial.measured(y)
        m = optical.SEED.copy()
        uv = optical.design(optical.center(t.ends)) @ m
        tape = {"turns": q, "uv": uv}
        bad = y[0].copy()
        # Force a single collapsed edge even after tick-1 chord transport.
        bad[1, 4] = bad[1, 3]
        ends = t.ends.copy()
        ends[1] = ends[0]
        ok = {name: y[0] for name in ("joint", "bank", "guided", "median")}
        records = short([problem(28, 1), problem(27, 5)])
        with patch(
            "forge.film_model.routes", return_value=(ends, dict(ok, geodesic=bad), {})
        ):
            _, x, _ = run.hypotheses(tape, tape, None, (m, None, records, None, None))
        self.assertEqual(set(x), set(run.RECIPES))
        for name, v in x.items():
            if name.startswith("geodesic"):
                self.assertEqual(
                    metrics.evaluate(v, y, metrics.before(y))["mm"], 1000.0
                )
            else:
                self.assertTrue(np.isfinite(v).all())
        with self.assertRaisesRegex(ValueError, "sensor corrupt"):
            fm.guarded(t, lambda: (_ for _ in ()).throw(ValueError("sensor corrupt")))

    def test_unqueried_displacement_mask_in_feedback_margin(self):
        y, _ = problem(27)
        x = y.copy()
        x[5:, :, strip.SITES] += 0.1
        known = metrics.before(y)
        changed = strip_score.response(x, y, known)
        exact = strip_score.response(y, y, known)
        pairs = {
            k: {"v": changed, "t": exact}
            for k in ("20261021_1", "20261021_2", "20261021_3")
        }
        a = score.keep(pairs, "v", "t", True, masked=True)
        b = score.keep(pairs, "v", "t", True)
        self.assertEqual(a["cost_mm"], 0.0)
        self.assertTrue(a["checks"]["one_second"])
        self.assertFalse(a["checks"]["edges"])
        self.assertGreater(b["cost_mm"], 1.0)
        self.assertFalse(b["checks"]["one_second"])


if __name__ == "__main__":
    unittest.main()
