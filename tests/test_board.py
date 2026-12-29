"""Observation budgets, causality and decisions for planar recordings."""

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.board import (
    data,
    decision,
    forecast,
    learned,
    model,
    monitor,
    source,
    strip_score,
)
from forge import lead, optical, ribbon, strip
from forge.planar import Trial
from forge.sources import ROOT


def problem(ticks=34, seed=0):
    rng = np.random.default_rng(seed)
    a = np.arange(ticks)[:, None, None]
    z = np.arange(16)[None, None, :] / 15.0
    c = np.arange(4)[None, :, None]
    x = 0.21 + 0.6 * z + 0.024 * np.sin(0.2 * a + c) + 0.05 * np.sin(2 * z + c)
    y = 0.29 + 0.17 * c + 0.025 * np.cos(0.3 * a) + 0.07 * np.sin(5 * z + c)
    base = np.stack([x, y], axis=-1)
    base += rng.normal(0, 0.0006, size=base.shape)
    q = 0.24 * np.sin(0.21 * np.arange(ticks)[:, None] + 0.7 * np.arange(5))
    q[:2] = 0.0
    return base, q


def short(records):
    return model.memories([{"y": y, "turns": q} for y, q in records])


class RecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/planar.mk", "board"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        cls.archive = short([problem(20 + j, j) for j in range(4)])

    def test_registry(self):
        a, b = data.names(False)
        self.assertEqual(len(a), 8)
        self.assertEqual(len(b), 25)
        self.assertFalse(set(b).intersection(data.names(True)[1]))
        self.assertEqual(b[0], "20261021_170550")
        self.assertEqual([len(g) for g in decision.sets(b).values()], [25, 9, 16, 3, 6])
        expected = {*model.SPECIAL, *model.RIVALS}
        self.assertEqual(len(expected), 87)
        self.assertEqual(len(model.RIVALS), 71)
        self.assertEqual(len(forecast.ORDINARY), 84)
        self.assertFalse(set(model.SPECIAL).intersection(model.RIVALS))
        self.assertTrue(set(model.BLIND) < set(model.RIVALS))
        if data.LOCK.exists():
            from benchmarks.io import read

            self.assertEqual(data.fingerprint(), read(data.LOCK))

    def test_restrictions(self):
        with self.assertRaises(ValueError):
            source.check(b"altered", {"bytes": 7, "sha": "bad"})
        with self.assertRaises(ValueError):
            source.fetch(ROOT / "work", "../violation", {})
        with TemporaryDirectory(ignore_cleanup_errors=True) as d:
            p = Path(d) / "v.npz"
            h = data.deposit(p, ends=np.arange(6))
            self.assertEqual(set(data.retrieve(p, h, ("ends",))), {"ends"})
            with self.assertRaises(ValueError):
                data.retrieve(p, h, ("ends", "answers"))
            p.write_bytes(p.read_bytes() + b"changed")
            with self.assertRaises(ValueError):
                data.retrieve(p, h)

    def test_duplicates(self):
        x, _ = problem(20)
        self.assertTrue(data.windows(x[:13]) & data.windows(x[8:]))
        self.assertFalse(data.windows(x[:13]) & data.windows(x[9:]))
        self.assertFalse(data.windows(x) & data.windows(x + 0.0001))

    def test_causal_archival_lookup(self):
        x, q = problem(42, 5)
        t = Trial.measured(x, optical.rotations(q, 1))
        pred = lead.predict(t, self.archive)
        for n in (4, 9, 32):
            yp = x.copy()
            yp[n:] += 0.2
            alt = q.copy()
            alt[n - 1 :] += 1.0
            alt = Trial.measured(yp, optical.rotations(alt, 1))
            np.testing.assert_array_equal(pred[:n], lead.predict(alt, self.archive)[:n])
            s = Trial(t.start, t.ends[:n], t.angle[:n])
            np.testing.assert_array_equal(pred[:n], lead.predict(s, self.archive))
            self.assertTrue(
                np.array_equal(learned.features(t, True)[:n], learned.features(s, True))
            )
        a = x.copy()
        a[2:, :, 1:-1] += 4.0
        u = Trial.measured(a, t.angle)
        np.testing.assert_array_equal(pred, lead.predict(u, self.archive))
        weights = lead.match(t, self.archive).weights()
        np.testing.assert_allclose(weights.sum(0), 1.0, atol=1.0e-12)
        self.assertGreater(weights.min(), 0.0)

    def test_alignment(self):
        rng = np.random.default_rng(777)
        costs = rng.uniform(0.0, 50.0, (51, 17))
        candidate = lead.history(costs)
        # Enumerate possible states with explicit predecessor loops.
        values = {i: i * 20.0 + costs[0, i] for i in range(5)}
        self.assertEqual(candidate[0], min(values, key=values.get))
        trap = np.full((5, 8), 1.0e4)
        trap[0, 6] = 0.0
        self.assertEqual(lead.history(trap)[0], 0)
        self.assertEqual(lead.history(np.zeros((4, 9)))[0], 0)
        for j, cost in enumerate(costs[1:], 1):
            new = {}
            for old, w in values.items():
                for step in (0, 1, 2):
                    k = old + step
                    if k < len(cost):
                        q = cost[k] + 0.9 * (w + 125.0 * (step - 1) ** 2)
                        new[k] = min(q, new.get(k, float("inf")))
            values = new
            self.assertEqual(candidate[j], min(values, key=values.get))

    def test_contact_budgets(self):
        for family in model.LAWS:
            rows = model.grid(family)
            self.assertEqual(len(rows), 24)
            self.assertEqual(len(set(rows)), 24)
        a = model.Contact.fit(self.archive, True)
        self.assertEqual(len(set(a.lookup)), 24)
        for row in a.rows["varied"]:
            self.assertIn(row, a.lookup)
        t = self.archive[0].trial
        m = lead.match(t, self.archive)
        out, choices, curves = a.emit(t, m, m.weights())
        z = choices["switch"]
        for i, k in enumerate(model.WITHIN):
            self.assertTrue((choices[k] // 24 == i).all())
        np.testing.assert_array_equal(
            choices["latched"], np.broadcast_to(z[2], z.shape)
        )
        for j, i in np.ndindex(z.shape):
            np.testing.assert_array_equal(out["switch"][j, i], curves[z[j, i], j, i])

    def test_image_stage_no_free_start(self):
        x, q = problem(15, 12)
        k = x[:, :, [0, -1]]
        moved = x.copy()
        moved[1, :, 1:-1] += 0.22
        a = forecast.propagate(x[0], k, q, self.archive)
        b = forecast.propagate(moved[0], moved[:, :, [0, -1]], q, self.archive)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a[0], x[0], atol=1.0e-13)
        self.assertGreater(np.abs(a[1] - x[1]).max(), 1.0e-4)

    def test_fixture_projection(self):
        origin = np.array([0.44, 1.03])
        u = optical.design(origin) @ optical.SEED
        grid = np.indices((1000, 1330)).transpose(1, 2, 0)[..., ::-1]
        r = (grid - u) / optical.SCALE
        weights = np.linalg.norm(r, axis=-1)
        img = np.where(weights < 6.0, 0, 240).astype(np.uint8)
        crop, corner = optical.patch(img, origin[None])
        a, quality = optical.locate(
            crop, (u + [1.5, 0.25]) - corner + optical.REGION, 4
        )
        self.assertGreater(quality[0], 180.0)
        self.assertLess(np.linalg.norm(a[0] + corner[0] - optical.REGION - u), 2.6)

    def test_correlator_angle_and_prefix(self):
        n = 18
        center = np.broadcast_to(np.array([0.4, 0.8]), (n, 5, 2)).copy()
        coord = optical.design(center) @ optical.SEED
        origins = np.rint(coord)
        grid = np.indices((117, 211)).transpose(1, 2, 0)[..., ::-1]
        r = (grid - optical.REGION + (origins - coord)[0, 0]) / optical.SCALE
        norm = np.linalg.norm(r, axis=-1)
        angle = np.arctan2(r[..., 1], r[..., 0])
        spin = 0.08 * np.maximum(0, np.arange(n) - 1)
        arr = []
        for a in spin:
            v = angle - a
            light = 130.0 + 51.0 * np.sin(5 * v) + 38.0 * np.cos(2 * v)
            arr.append(np.where(norm < 6, 0.0, np.where(norm < 11, 240.0, light)))
        patches = np.broadcast_to(np.uint8(arr)[:, None], (n, 5, 117, 211))
        turns, _ = optical.angles(center, patches, origins, optical.SEED)
        np.testing.assert_allclose(turns[:, 1], spin, rtol=0.0, atol=0.12)
        cut = optical.angles(center[:10], patches[:10], origins[:10], optical.SEED)[0]
        np.testing.assert_array_equal(turns[:10], cut)
        self.assertEqual(optical.rotations(turns, 1)[2, 2, 1], 0.0)

    def test_geometric_hypotheses(self):
        x, _ = problem()
        bank = np.repeat(x[:1], 3, axis=0)
        bank[1, 0, 7:10, 0] += 0.028
        bank[2, 0, 7:10, 0] -= 0.028
        weight = np.array([0.5, 0.25, 0.25])
        i, j, gain = ribbon.suggestion(bank, weight)
        self.assertEqual(i, 0)
        self.assertIn(j, (7, 8, 9))
        self.assertGreater(gain.max(), 0.0005)
        update = ribbon.inspect_pose(bank, weight, (i, j, bank[1, i, j]))
        self.assertLess(np.abs(update - bank[1]).max(), 1.0e-5)
        with self.assertRaises(ValueError):
            ribbon.inspect_pose(bank, weight, (1, 0, [0.1, 0.2]))

    def test_decision(self):
        keys = data.names(False)[1]

        def row(v):
            return {"mm": v, "delta_mm": 1.0, "edge_mm": 2.0, "failed": 0}

        test = {"gain": ("candidate", ("a", "b"), "mm")}
        data_set = {
            k: {"a": row(9.0), "b": row(12.0), "candidate": row(7.0)} for k in keys
        }
        first = decision.decide(data_set, False, test)["gain"]
        self.assertTrue(first["pass"])
        self.assertEqual(first["rival"], "a")
        data_set[keys[-1]]["candidate"]["failed"] = 1
        self.assertFalse(decision.decide(data_set, False, test)["gain"]["pass"])
        for k in keys[-9:]:
            data_set[k]["candidate"] = row(9.1)
        result = decision.decide(data_set, False, test)["gain"]
        self.assertFalse(result["pass"])
        self.assertTrue(result["checks"]["absolute"])
        self.assertEqual(result["wins"], 16)
        with self.assertRaises(ValueError):
            decision.decide({k: data_set[k] for k in keys[1:]}, False, test)


class StripTests(unittest.TestCase):
    def test_detectors(self):
        tone = np.full((4, 97), 172.0)
        tone[0, 66:71] = 32.0
        tone[1, 15:20] = 40.0
        tone[1, 77:82] = 40.0
        tone[2, :] = 20.0
        values = strip.detect(tone)
        self.assertAlmostEqual(values[0], 20.0)
        self.assertTrue(np.isnan(values[1:]).all())
        for j, x in enumerate(tone):
            np.testing.assert_equal(values[j], strip.detect(x))

    def test_physical_offset(self):
        x, _ = problem(15)
        a = np.array([0.12, 0.53])
        y = x.copy()
        y[:, :, 1:-1] += a
        z = strip.axial(x, y)
        np.testing.assert_array_equal(z[:, :, [0, -1]], x[:, :, [0, -1]])
        d = np.diff(x, axis=2)

        def edge_error(q):
            return (np.square((np.diff(q - x, axis=2) * d).sum(-1))).sum()

        self.assertLess(edge_error(z), edge_error(y))
        np.testing.assert_allclose(strip.axial(x, y, 0.0), y, atol=1.0e-14)

    def test_budget_future_and_poison(self):
        x, _ = problem(35)
        p = strip.isotropic() + np.eye(28)
        tape = np.random.default_rng(1).normal(size=(35, 12))
        tape[8:12, 3:6] = np.nan
        out, logs = monitor.run_filter(x, p, tape)
        monitor.verify(x, p, tape, out, logs, tuple(logs))
        attacked = tape.copy()
        attacked[12:] = 33.0
        y, _ = monitor.run_filter(x, p, attacked)
        for k, v in out.items():
            np.testing.assert_array_equal(y[k][:13], v[:13])
        self.assertGreater(np.abs(y["cycle"][13] - out["cycle"][13]).max(), 0.0001)
        self.assertEqual(logs["batch"][:13].sum(), 0)
        self.assertEqual(logs["batch"][13].sum(), 12)
        self.assertTrue(np.all(logs["cycle"][2:14].sum(0) == 1))
        for j in range(2, len(x) - 1):
            self.assertEqual(logs["balanced"][j].argmax() // 3, (j - 2) % 4)

    def test_posterior_density(self):
        x, _ = problem(17)
        m = strip.RayFilter.new("active", strip.isotropic() + np.eye(28))
        for j in range(2, len(x)):
            _, n = strip.aim(x[j])
            site = m.select(n)
            wrong = ((site[0] + 1) % 12,)
            with self.assertRaises(ValueError):
                m.receive(n, wrong, [0.0])
            with self.assertRaises(ValueError):
                m.receive(n, site, [100.0])
            m.receive(n, site, [0.1])
            self.assertGreater(np.linalg.eigvalsh(m.covariance).min(), 0.0)
        self.assertEqual(len(strip.TARGETS), 9)
        self.assertFalse(set(strip.TARGETS) & set(strip.SITES))
        np.testing.assert_equal(strip_score.detector_truth(x, x)[2:-1], 0.0)
