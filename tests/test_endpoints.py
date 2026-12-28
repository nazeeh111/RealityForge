import io
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from forge.balance import (
    equilibrate,
    grip_hypothesis,
    hold,
    load_map,
    shape,
    simple,
    single,
)
from forge.endpoint import MENUS, METHODS, PRIMARY, forecast
from forge.geometry import Law, compile_model
from forge.world import Trial, axes
from scripts.markerless import decision, order_chain, unpack


def fixture(n=14, steps=18):
    frac = np.linspace(0, 1, n)
    x = np.stack(
        [0.6 * frac, 0.012 * np.sin(frac * 4.0), 0.4 - 0.5 * frac * (1 - frac)], axis=1
    )
    y = np.repeat(x[None], steps, axis=0)
    y[2:, 0, 1] += np.linspace(0, 0.14, len(y) - 2)
    y[2:, -1, 2] -= np.linspace(0, 0.085, len(y) - 2)
    return Trial.measured([list(range(n))], [0, n - 1], y, 1.0 / 30.0), y


class TestEndpointTransfer(unittest.TestCase):
    def test_gravity(self):
        for n in (6, 14, 15):
            t, _ = fixture(n)
            for clamp in (False, True):
                q = grip_hypothesis(t, clamp)
                g = shape(t)[0]
                m = equilibrate(compile_model(g, Law(), q), q)
                A, k = load_map(m, q)
                pose = t.start[1]
                residual = [
                    np.linalg.norm(pose[int(a)] - pose[int(b)]) - l
                    for a, b, l, *_ in m.links
                ]
                rot = axes(pose, q.material_frame)
                for a, b, c, u, _, *r in m.bends:
                    residual.extend(
                        pose[int(b)]
                        - (1 - u) * pose[int(a)]
                        - u * pose[int(c)]
                        - rot @ r
                    )
                f = A @ (np.array(residual) * k)
                expected = np.zeros((len(q.free), 3))
                expected[:, 2] = 9.81 * m.mass[q.free]
                np.testing.assert_allclose(f, expected.ravel(), atol=1.0e-7)
                self.assertEqual(len(t.free), n - 2)
                self.assertEqual(len(q.free), n - (4 if clamp else 2))

    def test_held_stationary_and_catenary(self):
        t, _ = fixture(11)
        t = hold(t)
        g = shape(t)
        x, z = single(g[0], t, "memory", 2600, True)
        np.testing.assert_array_equal(x, z)
        y = simple(t, g)["catenary"]
        np.testing.assert_allclose(y[:, [0, -1]], t.driver[:, [0, -1], 1:])
        self.assertLess(np.min(y[2, :, 2]), 0.4)
        self.assertLessEqual(
            np.linalg.norm(np.diff(y[2], axis=0), axis=1).sum(), g[1].sum() + 1.0e-9
        )

    def test_corpus(self):
        t, y = fixture()
        u = y.copy()
        u[3:, 2:6, :] += 1.0

        def convert(x):
            raw = io.BytesIO()
            np.savez(
                raw,
                full=x[:, :, [0, 2, 1]] * [1000, -1000, 1000],
                edge_connection=np.stack([np.arange(1, 14), np.arange(13)], axis=1)[
                    ::-1
                ],
            )
            return unpack(raw.getvalue(), "rope")

        a, actual, ids = convert(y)
        b, _, _ = convert(u)
        np.testing.assert_allclose(actual, y)
        np.testing.assert_allclose(a.driver, t.driver)
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertEqual(ids, list(range(14)))
        with self.assertRaisesRegex(ValueError, "path"):
            order_chain([[0, 1], [1, 2], [1, 3]], 4)

    def test_causal(self):
        t, _ = fixture(6, 11)
        rng = np.random.default_rng(314)
        coefficients = {"delay": rng.standard_normal(43)}
        for m in MENUS:
            coefficients[m + "_direct"] = rng.standard_normal(52)
            coefficients[m + "_transfer"] = rng.standard_normal(60)
        x, errors, _ = forecast(t, coefficients)
        self.assertFalse(errors)
        self.assertEqual(set(x), set(METHODS))
        d = t.driver.copy()
        d[7:, 0, 2] += 0.16
        y, errors, _ = forecast(replace(t, driver=d), coefficients)
        self.assertFalse(errors)
        for m in METHODS:
            np.testing.assert_allclose(x[m][:7], y[m][:7], atol=1.0e-12, rtol=0)
        self.assertGreater(np.max(np.abs(x[PRIMARY][7:] - y[PRIMARY][7:])), 0.01)

    def test_faults_are_local(self):
        t, _ = fixture(6, 9)
        coefficients = {"delay": np.zeros(43)}
        for m in MENUS:
            coefficients[m + "_direct"] = np.zeros(52)
            coefficients[m + "_transfer"] = np.zeros(60)
        ref, _, _ = forecast(t, coefficients)
        with patch("forge.endpoint.hold", side_effect=ValueError("control failed")):
            partial, errors, _ = forecast(t, coefficients)
            broken = {
                m + "_" + s for m in MENUS for s in ("anchored", "gated", "transfer")
            }
            self.assertEqual(set(errors), broken)
            self.assertEqual(set(ref) - set(partial), broken)
            for key in partial:
                np.testing.assert_array_equal(ref[key], partial[key])
        with patch("forge.endpoint.catenary", side_effect=ValueError("bad catenary")):
            rest, errors, _ = forecast(t, coefficients)
            self.assertEqual(set(errors), {"catenary"})
            for key in rest:
                np.testing.assert_array_equal(ref[key], rest[key])

    def test_identical_stiffness_grid(self):
        rates = sorted(x[1] for x in MENUS["mixed"])
        for name, slots in MENUS.items():
            self.assertEqual(len(slots), 8)
            if name.startswith("cross_"):
                self.assertEqual(sorted(x[1] for x in slots), rates)
                self.assertLessEqual(len(set(slots)), 4)

    def test_roster(self):
        roster = [{"key": "a", "object": "rope"}, {"key": "b", "object": "wire"}]
        rows = [
            dict(
                **x, method=m, mm=10 if m == PRIMARY else 14, trigger_mm=4, online_mm=0
            )
            for x in roster
            for m in METHODS
        ]
        self.assertTrue(decision(rows, roster)[2]["passed"])
        with self.assertRaisesRegex(ValueError, "Missing"):
            decision(rows[: len(METHODS)], roster)
        next(r for r in rows if r["method"] == PRIMARY)["mm"] = 1000
        self.assertFalse(decision(rows, roster)[2]["passed"])
