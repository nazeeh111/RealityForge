from dataclasses import replace
import unittest
import numpy as np
from forge.world import Trial, axes, Model, solve, edges
from forge.geometry import Law, compile_model, reconstruct
from forge.inverse import Inverse, balance
from forge.planning import best_probe, value, decide, native
from pathlib import Path


def fixture(points=None, chains=None, anchors=None, count=61):
    if points is None:
        points = [
            [0.0, 0.0, 0.35],
            [0.06, 0, 0.3],
            [0.12, 0, 0.25],
            [0.20, 0, 0.28],
            [0.27, 0, 0.32],
            [0.12, 0.05, 0.2],
            [0.13, 0.07, 0.12],
        ]
    y = np.tile(np.asarray(points, dtype=float), (count, 1, 1))
    chains = chains or [[0, 1, 2, 3, 4], [2, 5, 6]]
    anchors = anchors or [0, 1, 3, 4]
    t = Trial.measured(chains, anchors, y)
    g = reconstruct(chains, t.material_frame, [y])
    return t, g


class PhysicsTests(unittest.TestCase):
    def test_refinement(self):
        t, g = fixture(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0]], [[0, 1, 2]], [0, 1]
        )
        for mode in ("refined", "median"):
            m = compile_model(g, Law(contact="socket", geometry=mode), t)
            pose = t.start[1]
            if mode == "refined":
                np.testing.assert_allclose(m.latent[1, 0], [0.10625, 0.05, 0])
                self.assertAlmostEqual(m.mass.sum(), g.mass.sum())
                pose = np.vstack((pose, m.latent[1]))
            a, b, c, u, _, *r = next(row for row in m.bends if row[1] == 1)
            target = (pose[int(b)] - (1 - u) * pose[int(a)] - u * pose[int(c)]) @ axes(
                pose, t.material_frame
            )
            np.testing.assert_allclose(target, r, atol=1.0e-12)

    def test_branch_and_preload(self):
        t, g = fixture(
            [
                [0.0, 0.0, 0.4],
                [0.07, 0.0, 0.4],
                [0.14, 0.0, 0.4],
                [0.07, 0.09, 0.4],
                [0.07, 0.09, 0.32],
            ],
            [[0, 1, 2], [1, 3, 4]],
            [0, 2],
        )

        def compiled(k):
            return compile_model(
                g, Law(geometry="refined", branch=k, material="set", memory=0.6), t
            )

        a, b = compiled(1.0), compiled(3.0)
        self.assertIsNotNone(a.latent)
        # Landmark 5 is generated on the high-curvature side branch.
        row = np.where(a.bends[:, 1] == 5)[0][0]
        self.assertAlmostEqual(b.bends[row, 4] / a.bends[row, 4], 3.0)
        self.assertGreater(np.linalg.norm(a.bends[row, 5:]), 0)
        self.assertEqual(solve(a, t)[0].shape[1], 5)
        self.assertEqual(solve(a, t, True)[0].shape[1], 7)
        for row in np.where(a.bends[:, 1] >= 5)[0]:
            self.assertAlmostEqual(b.bends[row, 4] / a.bends[row, 4], 3.0)

    def test_isolated_grip_and_unknown_contact(self):
        original, g = fixture()
        x = np.repeat(original.start[1:2], 60, axis=0)
        t = Trial.measured(original.chains, [2, 3, 4], x)
        # Isolate node 1, plus a far paired grip.
        t = Trial.measured(t.chains, [1, 3, 4], x)
        self.assertEqual(t.material_frame, original.material_frame)
        a = compile_model(g, Law(contact="pivot"), t)
        b = compile_model(g, Law(contact="socket"), t)
        self.assertNotIn(1, a.bends[:, 1])
        self.assertIn(1, b.bends[:, 1])
        xa, _ = solve(a, t)
        xb, _ = solve(b, t)
        self.assertGreater(np.max(abs(xa[:, 0] - xb[:, 0])), 0.001)
        np.testing.assert_allclose(xa[:, t.fixed], x[:, t.fixed])
        clamped = replace(t, driver=t.driver.copy())
        clamped.driver[20:, 1] = 0
        released, flags = solve(b, clamped)
        self.assertEqual(flags[20, 1], 0)
        self.assertGreater(np.linalg.norm(released[-1, 1] - x[0, 1]), 0.001)

    def test_fork_reaction_projection(self):
        t, g = fixture()
        p = t.start[0]
        free = t.free
        # Prescribe an arbitrary strained brace force. It must not appear
        # as a residual load if all reaction directions are profiled out.
        a, b, _ = g.braces[0]
        force = np.zeros_like(p)
        force[b] = p[b] - p[a]
        force[a] = -force[b]
        tree = edges(g.chains)
        z = force[free].ravel()
        p0 = balance(t.start, free, tree)
        p1 = balance(t.start, free, np.vstack([tree, [(a, b)]]))
        self.assertGreater(np.linalg.norm(p0[0] @ z), 0.001)
        self.assertLess(np.linalg.norm(p1[0] @ z), 1e-5)

    def test_gravity_loaded_brace(self):
        # The only free point hangs between a branch root and an offset
        # brace anchor. Its downward weight is in their span. No centerline
        # curvature preload is required.
        pos = [[0, 0, 0.4], [0.1, 0, 0.4], [0.2, 0, 0.4], [0.15, 0, 0.3], [0.2, 0, 0.2]]
        t, g = fixture(pos, [[0, 1, 2], [1, 3, 4]], [0, 1, 2, 4])
        law = Law(material="inverse", memory=1.0, bend=1000.0, penalty=0.05)
        y = np.repeat(t.start[1:2], 61, axis=0)
        old = Inverse.fit(g, [t], [y], brace_reactions=False).rest(g, law)
        new = Inverse.fit(g, [t], [y]).rest(g, law)
        self.assertGreater(np.linalg.norm(old), 1.0e-4)
        self.assertLess(np.linalg.norm(new), 1.0e-7)

    def test_sphere_between_markers(self):
        t, g = fixture(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]], [[0, 1, 2]], [0, 2]
        )
        m = compile_model(g, Law(), t)
        m = replace(
            m,
            settings=(2, 15, 3.0, 0.0, -1000.0, 0.0, 0.004, 0.01, 0.05, 0.003, 0.0, 0),
        )
        x, flags = solve(m, t)
        self.assertTrue(flags[2, 1] & 4)
        self.assertLess(x[2, 1, 1], -0.01)
        np.testing.assert_array_equal(x[:, 0], np.zeros((len(x), 3)))

    def test_self_crossing(self):
        t, g = fixture(
            [[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, -0.1, 0.001], [0.0, 0.1, 0.001]],
            [[0, 1, 2, 3]],
            [0, 3],
        )
        m = compile_model(g, Law(), t)
        m = replace(
            m, settings=(1, 6, 2.0, 0.0, -1000.0, 0.0, 0.005, 0.0, 0.0, 0.0, 0.0, 1)
        )
        x, flags = solve(m, t)
        self.assertTrue(np.any(flags[2] & 8))
        self.assertGreater(abs(x[2, 1, 2] - x[2, 2, 2]), 0.005)

    def test_drag_gravity_sweeps_and_floor(self):
        t, g = fixture()
        m = compile_model(g, Law(), t)
        free = np.zeros_like(t.driver)
        t = replace(t, driver=free)
        # Analytic symplectic Euler gravity drift, converging with dt.
        errors = []
        for sub in [1, 2, 4]:
            no_links = Model(
                m.mass,
                np.empty((0, 5)),
                np.empty((0, 8)),
                (sub, 8, 0.0, 9.81, -1000.0, 0.2, 0.004, 0.0, 0.0, 0.0, 0.0, 0),
            )
            x, _ = solve(no_links, t)
            elapsed = (len(x) - 2) * t.dt
            h = elapsed * elapsed * 9.81 * 0.5
            errors.append(abs((x[1, 0, 2] - x[-1, 0, 2]) - h))
        np.testing.assert_allclose(np.array(errors[1:]) / errors[:-1], 0.5, atol=1.0e-8)
        ground = replace(
            m, settings=(2, 15, 3.0, 9.81, 0.0, 0.4, 0.004, 0.0, 0.0, 0.0, 0.0, 0)
        )
        x, f = solve(ground, t)
        self.assertGreaterEqual(x[2:, :, 2].min(), 0.004 - 1.0e-12)
        self.assertTrue(np.any(f & 2))

    def test_tension_only(self):
        t, g = fixture(
            [[0.0, 0.0, 0.1], [0.08, 0.0, 0.1], [0.16, 0.0, 0.1]], [[0, 1, 2]], [0, 2]
        )
        t = replace(t, driver=np.zeros_like(t.driver))

        def run(kind):
            m = compile_model(g, Law(material=kind, scale=1.1), t)
            m = replace(
                m,
                settings=(1, 10, 1.0, 0.0, -1000.0, 0.4, 0.004, 0.0, 0.0, 0.0, 0.0, 0),
            )
            return solve(m, t)[0]

        self.assertLess(run("straight")[2, 0, 0], -0.005)
        self.assertAlmostEqual(run("cord")[2, 0, 0], 0.0)

    def test_model_roundtrip_and_bad_index(self):
        t, g = fixture()
        m = compile_model(g, Law(geometry="refined"), t)
        a = solve(m, t)[0]
        np.testing.assert_array_equal(
            a, solve(Model.parse(m.to_dict()), Trial.parse(t.to_dict()))[0]
        )
        m.links[0, 0] = 9999
        with self.assertRaisesRegex(ValueError, "link"):
            solve(m, t)


class ProbeTests(unittest.TestCase):
    def test_decision_knots_and_equivalence(self):
        w = [0.5, 0.5]
        loss = [[0, 100], [100, 0]]
        self.assertEqual(decide(w, loss), (0, 50.0, 50.0))
        i, th, v, p = best_probe(w, loss, [[0.0, 0.0], [0.1, 0.11], [0.0, 20.0]])
        self.assertEqual(i, 2)
        self.assertAlmostEqual(v, 50.0)
        self.assertAlmostEqual(
            value([0.25, 0.25, 0.5], [[0, 0, 100], [100, 100, 0]], [0, 0, 1]), v
        )
        self.assertEqual(value(w, loss, [0.5, 0.5]), 0.0)

    @unittest.skipUnless(
        Path("build/decision.so").exists(), "optional native Blood rebuild"
    )
    def test_native(self):
        rng = np.random.default_rng(24)
        for _ in range(80):
            w = rng.random(5)
            c = rng.random((8, 5)) * 100
            p = rng.random(5)
            np.testing.assert_allclose(
                native(w, c, p), (*decide(w, c), value(w, c, p)), atol=1.0e-10
            )
