"""Information budget, causal lift and deliberately hard baselines."""

import unittest
from dataclasses import replace

import numpy as np

from experiments.sweep.evaluate import FIELDS, ORACLE, metric, summarize
from experiments.sweep.method import BASES, PRIMARY, channels, methods, specs
from experiments.sweep.packet import Filter, Plan, residual, scored, sites, training
from experiments.sweep.roster import NAMES
from forge.engine import transport
from forge.geometry import reconstruct
from forge.sources import layout
from forge.world import Trial, edges


def stream(name, frames=93):
    paths, locked, n = layout(name)
    q = np.zeros((n, 3))
    q[paths[0], 0] = np.arange(len(paths[0])) * 0.043
    for j, p in enumerate(paths[1:]):
        for k, node in enumerate(p[1:]):
            q[node] = q[p[0]] + [0, 0.038 * (k + 1) * (-1) ** j, 0.006 * (k + 1) * j]
    ids = np.arange(n)[None, :]
    tick = np.arange(frames)[:, None]
    x = np.broadcast_to(q, (frames, n, 3)).copy()
    x[:, :, 1] += 0.026 * np.sin(ids * 0.23 + tick * 0.09)
    x[:, :, 2] += 0.041 * np.cos(ids * 0.26 + tick * 0.08)
    return Trial.measured(paths, locked, x), x


class Schedules(unittest.TestCase):
    def test_one_channel(self):
        for name in NAMES:
            t, y = stream(name, 500)
            ids = sites(t)
            counts = {"cycle": 497, "slow": 488, "burst": 497 // len(ids) * len(ids)}
            self.assertEqual(set(scored(t)) | set(ids), set(t.free))
            for key, q in channels(t).items():
                v, j = q.index(t)
                self.assertEqual(len(v), counts.get(key, 497))
                self.assertFalse(set(scored(t)) & set(j))
                self.assertLessEqual(v.max() + q.delay, len(y) - 1)
                self.assertGreaterEqual(v.min(), 2)
                if q.kind != "burst":
                    np.testing.assert_array_equal(v, np.arange(2, len(y) - q.delay))
                self.assertTrue(
                    np.all(
                        np.bincount(v).cumsum()
                        <= np.maximum(0, np.arange(v.max() + 1) - 1)
                    )
                )
            self.assertEqual(len(methods(t)), len(set(methods(t))))
            self.assertIn(PRIMARY, methods(t))
            pairs = [
                (i, j) for i, j in edges(t.chains) if i in scored(t) and j in scored(t)
            ]
            self.assertGreaterEqual(len(pairs), 1)

    def test_training_features_are_observable(self):
        for name in ("BDLO6", "DLO2"):
            t, y = stream(name)
            p = transport(t)
            err = residual(t, p, y)
            for q in channels(t).values():
                for plan in [q, Plan((q.order[0],) * len(sites(t)), "static")]:
                    z = y[plan.index(t)]
                    x, _ = plan.design(t, p, z)
                    self.assertFalse(x[:3].any())
                    for j in range(plan.k):
                        design, labels = training([err], *plan.phase(j))
                        ix = np.arange(2, len(y))
                        sel = ix[ix % plan.k == j]
                        np.testing.assert_allclose(design[sel - 2], x[sel], atol=1e-12)
                        np.testing.assert_allclose(
                            labels[sel - 2], err[sel].reshape(len(sel), -1)
                        )
            with self.assertRaises(ValueError):
                Plan(sites(t), delay=0).index(t)
            with self.assertRaises(ValueError):
                Plan((scored(t)[0].item(),)).index(t)

    def test_prediction_is_prefix_invariant(self):
        t, y = stream("BDLO6")
        p = transport(t)
        rest = reconstruct(t.chains, t.frame, [y]).rest
        trained = residual(t, p, y)
        for label, (code, plan, variant) in specs(t).items():
            with self.subTest(method=label):
                z = y[channels(t)[code].index(t)]
                g = Filter.fit(t, [trained], plan, rest, variant)
                prediction = g.apply(t, p, z)
                np.testing.assert_array_equal(prediction[:3], g.apply(t, p, z + 1)[:3])
                # No slot from the future can influence an earlier estimate.
                for cut in (3, 17, 48, len(y) - 1):
                    u = replace(t, driver=t.driver[:cut])
                    samples, _ = plan.index(u)
                    np.testing.assert_allclose(
                        g.apply(u, p[:cut], z[: len(samples)]),
                        prediction[:cut],
                        atol=1e-12,
                    )
                    fake = z.copy()
                    fake[len(samples) :] += 0.15
                    np.testing.assert_allclose(
                        g.apply(t, p, fake)[:cut], prediction[:cut], atol=1e-12
                    )
                with self.assertRaises(ValueError):
                    g.apply(t, p, y)
                np.testing.assert_array_equal(prediction[:, t.fixed], y[:, t.fixed])

    def test_boundary_excludes_all_free_trajectories(self):
        for name in NAMES:
            t, y = stream(name)
            perturbed = y.copy()
            perturbed[2:, t.free] += np.random.default_rng(430).normal(
                size=y[2:, t.free].shape
            )
            v = Trial.measured(t.chains, t.fixed, perturbed)
            self.assertEqual(v.driver.tobytes(), t.driver.tobytes())
            self.assertEqual(v.start.tobytes(), t.start.tobytes())
            self.assertFalse(v.driver[:, t.free].any())
            np.testing.assert_array_equal(transport(v), transport(t))

    def test_one_tied_matrix(self):
        t, y = stream("BDLO6")
        rest = reconstruct(t.chains, t.frame, [y]).rest
        v = residual(t, transport(t), y)
        plan = Plan(sites(t))
        a = Filter.fit(t, [v], plan, rest, "tied")
        fixed = []
        for j in range(plan.k):
            _, idx = plan.phase(j)
            cols = np.argsort([plan.order.index(i) for i in idx])
            fixed.append(a.coef[j].reshape(4, plan.k, 3, -1)[:, cols, :, :])
        for v in fixed[1:]:
            np.testing.assert_array_equal(v, fixed[0])

    def test_scoring_excludes_inputs_and_addresses(self):
        for n in NAMES:
            t, y = stream(n)
            orig = y[:, scored(t)]
            expect = metric(t, y, orig)
            # Even perfect positions can cross the trigger threshold
            # before the closest approach to the station.
            self.assertGreaterEqual(expect["trigger_mm"], 0.0)
            self.assertTrue(
                all(v == 0.0 for k, v in expect.items() if k != "trigger_mm")
            )
            corrupt = y.copy()
            corrupt[2:, sites(t)] += 34.0
            corrupt[2:, t.fixed] += 21.0
            self.assertEqual(metric(t, corrupt, orig), expect)
            z = orig.copy()
            z[2:, :, 1] += 0.01
            val = metric(t, y, z)
            self.assertAlmostEqual(val["mm"], 10.0)
            self.assertAlmostEqual(val["response_mm"], 0.0)
            self.assertAlmostEqual(val["edge_mm"], 0.0)

    def test_ex_post_comparator_and_failure(self):
        rows = []
        inventory = {}
        for n in NAMES:
            t, _ = stream(n)
            inventory[n] = {"targets": ["a", "b"]}
            for j in (0, 1):
                for m in methods(t):
                    x = (
                        3.0
                        if m == PRIMARY
                        else (2.0 if m == "delay_short" + str(sites(t)[j]) else 9.0)
                    )
                    rows.append(
                        {
                            "object": n,
                            "clip": f"{j:03d}",
                            "method": m,
                            "failure": "",
                            **dict.fromkeys(FIELDS, x),
                        }
                    )
        obj, avg, decision = summarize(rows, inventory)
        self.assertEqual(set(BASES), {"delay", "revision", "preload", "transport"})
        self.assertEqual({r["mm"] for r in obj if r["method"] == ORACLE}, {5.5})
        self.assertEqual(decision["hindsight"]["reference_mm"], 2.0)
        self.assertEqual(decision["schedule"]["wins"], 11)
        self.assertTrue(decision["schedule"]["passed"])
        self.assertFalse(decision["hindsight"]["passed"])
        self.assertGreater(len(avg), 10)
        rows[0]["failure"] = "example"
        self.assertFalse(summarize(rows, inventory)[2]["schedule"]["passed"])
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1], inventory)


if __name__ == "__main__":
    unittest.main()
