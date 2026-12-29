"""Falsification cases from the independent pre-registration review."""

import subprocess
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from test_board import problem, short

from experiments.board import (
    decision,
    evaluate,
    learned,
    metrics,
    model,
    monitor,
    ray_audit,
    table,
)
from forge import lead, optical, strip
from forge.planar import Trial, solve
from forge.sources import ROOT


class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-f", "native/planar.mk", "board"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            check=True,
        )

    def test_zero_turn_ridge_uses_zero_turn_rollout(self):
        archive = short([problem(12 + i, i) for i in range(3)])
        expected = []
        for p in archive:
            t = replace(p.trial, angle=np.zeros_like(p.trial.angle))
            expected.extend((p.y - solve(t, lead.BASE)[0])[2:])
        bias = learned.fit(archive, False)[2].reshape(2, 4, 16, 2)
        np.testing.assert_allclose(
            bias[1], np.mean(expected, axis=0), rtol=0.0, atol=1.0e-14
        )
        optical_mean = learned.fit(archive, True)[2].reshape(2, 4, 16, 2)[1]
        self.assertGreater(np.max(np.abs(optical_mean - bias[1])), 0.00001)

    def test_hub_is_shared(self):
        records = short([problem(12 + i, i) for i in range(3)])
        for i, r in enumerate(records):
            r.trial.angle[2:, :, 0] = 0.2 * i
        t = records[0].trial
        m = lead.match(t, records, False)
        alt = np.ones((3, len(t.ends), 4))
        alt[:, :, 0] *= np.array([50, 2, 1])[:, None]
        w = alt / alt.sum(0)
        y = lead.infer_rotation(t, records, m, w)
        self.assertLess(np.ptp(y.angle[:, :, 0], axis=1).max(), 1.0e-15)

    def test_held_choices_equal_switch(self):
        a = short([problem(14 + i, i) for i in range(3)])
        cfg = model.Contact.fit(a, True)
        frozen = replace(cfg, moving=tuple(np.zeros_like(z) for z in cfg.moving))
        net = model.Model(
            a,
            True,
            learned.fit(a, True),
            frozen,
            tuple(
                np.broadcast_to(
                    (r.y - r.estimate)[:, :, None], (len(r.y), 4, 72, 16, 2)
                ).copy()
                for r in a
            ),
        )
        curves, info = net.emit(a[1].trial)
        np.testing.assert_array_equal(curves["cam_latched"], curves["cam_switch"])
        np.testing.assert_array_equal(
            curves["cam_paired_latched"], curves["cam_paired_regime"]
        )
        np.testing.assert_array_equal(
            curves["cam_paired_menu"], curves["cam_paired_regime"]
        )
        self.assertEqual(evaluate.transitions({"cam": info})["cam_between"], 0)
        labels = info["choice"].copy()
        labels[:, 0] = [0, 1, 24, 25, *([48] * (len(labels) - 4))]
        v = evaluate.transitions({"cam": {"choice": labels}})
        self.assertEqual(v["cam_between"], 1)
        self.assertEqual(v["cam_wire0_within"], 1)

    def test_large_start_cost_is_separate(self):
        x, _ = problem(12)
        self.assertEqual(
            metrics.location(11.0 * np.ones_like(x[0]), x[0], [])["start_failed"], 1
        )
        self.assertEqual(metrics.location(x[0], x[0], [])["start_failed"], 0)
        a = {"failed": 0, "mm": 5.0, "delta_mm": 2.0, "edge_mm": 2.0}
        d = {"20261021_160000": {"joint": {**a, "mm": 18.0}, decision.MAIN: a}}
        self.assertFalse(decision.initialization(d, True)["checks"]["mean"])

    def test_distinct_proximity_thresholds(self):
        p = np.zeros((10, 4, 16, 2))
        p[:, :, :, 0] = np.arange(16)[None, None, :] / 100.0
        p[:, :, :, 1] = np.array([0.0, 0.015, 0.5, 0.75])[None, :, None]
        y = p.copy()
        y[2:, 1, :, 1] = 0.005
        r = metrics.evaluate(y, p, metrics.before(p))
        self.assertEqual(r["near_fp"], 8)
        self.assertEqual(r["fp"], 0)
        self.assertEqual(r["tn"], 8 * 6)
        self.assertEqual(r["near_tn"], 8 * 5)

    def test_single_edge_and_reverse(self):
        v = np.r_[np.full(87, 255.0), np.full(10, 32.0)]
        self.assertTrue(np.isnan(strip.detect(v)))
        self.assertTrue(np.isnan(strip.detect(v[::-1])))
        h = np.zeros((6, 2))
        h[1, 0] = 1000.0
        h[0, 1] = 25.0
        frame = np.full((100, 100), 32, np.uint8)
        ray = strip.pixels(frame, h, np.array([[-0.039, 0.01]]), np.array([[1.0, 0.0]]))
        self.assertTrue(np.isnan(strip.detect(ray)[0]))

    def test_projection_association_is_not_transverse_displacement(self):
        p = np.zeros((1, 1, 2))
        n = np.array([[[0.0, 1.0]]])
        line = np.array([[[[-0.01, -0.03], [0.02, 0.0]]]])
        z = ray_audit.intersections(p, n, line)
        self.assertAlmostEqual(float(z[0, 0, 0, 0]), -20.0)
        self.assertEqual(float(n[0, 0] @ line[0, 0, -1]), 0.0)
        uv = np.zeros((1, 1, 97, 2))
        uv[0, 0, :, 1] = np.arange(97)
        q = np.array([[[7.0, 32.0], [0.0, 121.0]]])
        np.testing.assert_array_equal(ray_audit.close_uv(uv, q), [[[True, False]]])

    def test_monitor_replay_including_rod_control(self):
        y, _ = problem(40)
        v = np.zeros((len(y), 12))
        h = strip.isotropic()
        policies = ("site_0",)
        paths, logs = monitor.run_filter(y, h, v, policies)
        paths["rod_site_0"][-1, 0, 3, 1] += 0.02
        with self.assertRaises(AssertionError):
            monitor.verify(y, h, v, paths, logs, policies)

    def test_angle_diagnostics_and_settling(self):
        n = 9
        x = np.full((n, 5, 2), 0.5)
        z = np.zeros((n, 5, 117, 211), np.uint8)
        q, _, stats = optical.angles(x, z, x, optical.SEED, diagnostics=True)
        for s in stats:
            self.assertEqual((s["reference_bad"], s["max_hold"]), (1, n - 2))
        y, _ = problem(n)
        t = Trial.measured(y)
        mock = SimpleNamespace(HUB_CAVS=np.zeros((4, 3)), PLUG_CAV=np.zeros(3))
        q[0, 1] = 0.15
        with self.assertRaises(ValueError):
            table.controls(t.start[1], t.ends, q, mock)
        q[0] = 0.0
        a = table.controls(t.start[1], t.ends, q, mock)
        np.testing.assert_array_equal(a[1, :, 2], 0.0)

    def test_translation_alone_does_not_create_spin(self):
        n = 15
        h = np.zeros((6, 2))
        h[1, 0] = 1000.0
        h[2, 1] = 1000.0
        pt = np.repeat(
            np.column_stack([np.linspace(0.2, 0.34, n), np.full(n, 0.3)])[:, None],
            5,
            axis=1,
        )
        origin = np.rint(pt * 1000.0)
        grid = np.indices((117, 211)).transpose(1, 2, 0)[..., ::-1]
        r = (grid - optical.REGION) / optical.SCALE
        norm = np.linalg.norm(r, axis=-1)
        tone = 142.0 + 53.0 * np.sin(4 * np.arctan2(r[..., 1], r[..., 0]))
        crop = np.where(norm < 6.0, 0.0, np.where(norm < 11.0, 240.0, tone))
        images = np.broadcast_to(crop.astype(np.uint8), (n, 5, *crop.shape))
        turns, _, report = optical.angles(pt, images, origin, h, diagnostics=True)
        self.assertLess(np.abs(turns).max(), 1.0e-8)
        self.assertFalse(any(s["rejected"] for s in report))
