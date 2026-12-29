"""Causal response, calibration, design and recovery tests with synthetic data."""

import hashlib
import json
import struct
import unittest
from pathlib import Path

import numpy as np

from experiments.tendon.protocol import (
    FIELDS,
    KEYS,
    METHODS,
    VIEW,
    forecast,
    metric,
    summarize,
)
from experiments.tendon.run import check_repeats, waveform
from experiments.tendon.source import numeric
from forge.wrench import (
    ADAPT,
    NOISE,
    PROFILES,
    Adapter,
    Library,
    active,
    baseline,
    compile_profiles,
    phase,
    schedule,
    strain,
    streaming_profiles,
    system,
)


def synthetic(n=600):
    rng = np.random.default_rng(21)
    a = 30.0 * np.sin(np.arange(n) * 0.03) + 10 * np.sin(np.arange(n) * 0.017)
    examples = []
    for i in range(4):
        u = np.roll(a, 37 * i)
        y = (
            rng.normal(size=(n, 6)) * 0.04
            + 2 * np.cos(u[:, None] * 0.02 * (1.0 + 0.3 * i))
            + (u[:, None] / 20.0) * np.arange(6)
        ) * NOISE
        examples.append(np.column_stack([y, u]))
    return np.array(examples)


def mat5(a):
    def chunk(tag, b):
        return struct.pack("<II", tag, len(b)) + b + bytes((-len(b)) % 8)

    header = b"MATLAB 5.0 MAT-file".ljust(124, b" ") + b"\0\1IM"
    return header + chunk(
        14,
        chunk(6, struct.pack("<II", 6, 0))
        + chunk(5, np.asarray(a.shape, dtype="<i4").tobytes())
        + chunk(1, b"synthetic")
        + chunk(9, a.astype("<f8").tobytes(order="F")),
    )


class Tendon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic()
        cls.lib = Library.learn(cls.data)
        cls.y = cls.data[0, :, :6]
        cls.u = cls.data[0, :, 6]
        cls.matrix = compile_profiles(cls.lib)

    def test_parser_amendment(self):
        root = Path(__file__).resolve().parents[1]
        base = root / "experiments/tendon"
        original = json.loads((base / "lock-initial.json").read_text())
        current = json.loads((base / "lock.json").read_text())
        expected = "experiments/tendon/source.py"
        self.assertEqual(set(current), set(original))
        self.assertEqual([k for k in current if current[k] != original[k]], [expected])
        src = (root / expected).read_bytes()
        self.assertEqual(hashlib.sha256(src).hexdigest(), current[expected])
        before = src.replace(b'.strip(" ")', b"")
        self.assertEqual(hashlib.sha256(before).hexdigest(), original[expected])
        payload = mat5(synthetic(5000))
        self.assertEqual(len(b" testData"), len(b"synthetic"))
        renamed = payload.replace(b"synthetic", b" testData", 1)
        np.testing.assert_array_equal(
            numeric(renamed)["testData"], numeric(payload)["synthetic"]
        )

    def test_reader(self):
        for a in (synthetic(5000), synthetic(5000)[0]):
            b = mat5(a)
            np.testing.assert_array_equal(a, numeric(b)["synthetic"])
            for changed in (b[:150], b[:-1], b + b[128:]):
                with self.assertRaises(ValueError):
                    numeric(changed)
        with self.assertRaises(ValueError):
            numeric(mat5(np.full((5000, 7), np.nan)))

    def test_slider(self):
        q = strain(np.array([0.0, 0.5, 1.0, 1.0, 0.75, 0.5]), 0.5)
        np.testing.assert_allclose(q, [0.0, 1.0, 1.0, 1.0, 0.5, 0.0])
        self.assertEqual(phase(self.u, self.u[57:59]), 57)

    def test_incremental(self):
        profiles = streaming_profiles(self.lib, self.matrix, self.u)
        for length in (2, 89, 411, 600):
            expected = self.lib.profiles(self.u[:length])
            for name in PROFILES:
                np.testing.assert_allclose(
                    profiles[name][:, :length], expected[name], atol=1e-11
                )
        changed = self.u.copy()
        changed[408:] = 1.0
        alt = streaming_profiles(self.lib, self.matrix, changed)
        for key in PROFILES:
            np.testing.assert_allclose(
                alt[key][:, :408], profiles[key][:, :408], atol=1e-11
            )
        self.assertGreater(
            abs(alt["slip"][:, 408:] - profiles["slip"][:, 408:]).max(), 0.001
        )
        np.testing.assert_allclose(alt["phase"], profiles["phase"])

    def test_affine(self):
        group = self.lib.profiles(self.u)["phase"]
        ix = np.arange(20)
        for mode in ADAPT:
            adapter = Adapter.learn(group[:, ix], 15, self.y[ix], mode)
            np.testing.assert_allclose(adapter.weights.sum(0), 1.0, atol=1.0e-12)
            estimated = adapter.predict(group)
            exact = baseline(group, 15, ix, self.y[ix], mode)
            np.testing.assert_allclose(exact, estimated, atol=1.0e-11)
            changed = self.y.copy()
            changed[20:] += 40.0
            new = Adapter.learn(group[:, ix], 15, changed[ix], mode)
            np.testing.assert_array_equal(new.predict(group), estimated)

    def test_design(self):
        plans = schedule(self.u[:2], self.lib, 10, cutoff=320, limit=600)
        for k, ix in plans.items():
            self.assertEqual(len(ix), {"dense": 320, "start": 2}.get(k, 16))
            self.assertTrue(np.all(ix[1:] > ix[:-1]))
            self.assertLess(max(ix), 320)
        # Independently recompute greedy risk after each possible addition.
        prof = self.lib.phase_profiles(self.u[:2], 600)
        _, g, reg = system(prof, 10, "joint")
        suffix = (g[320:, :3] * NOISE[:3, None]).reshape(-1, g.shape[2])
        gram = suffix.T @ suffix
        chosen = [0, 1]

        def risk(j):
            a = g[chosen + [j]].reshape(-1, g.shape[2])
            return np.trace(gram @ np.linalg.inv(reg + a.T @ a))

        for _ in range(14):
            chosen.append(
                min([i for i in range(19, 320, 20) if i not in chosen], key=risk)
            )
        np.testing.assert_array_equal(sorted(chosen), active(prof, 10, 320, 600))

    def test_forecasts(self):
        ix = np.array([0, 1])
        profiles = self.lib.profiles(self.u)
        y = forecast(profiles, 10, ix, self.y[ix])
        self.assertEqual(set(y), set(METHODS))
        with self.assertRaises(ValueError):
            forecast(profiles, 10, ix, self.y)
        for name, z in y.items():
            self.assertEqual(z.shape, self.y.shape, name)
        partial = forecast(self.lib.profiles(self.u[:60]), 10, ix, self.y[ix])
        for name, z in partial.items():
            np.testing.assert_allclose(y[name][:60], z, atol=1e-9)
        shift = self.y + np.array([0.0, 0.003, 0.004, 0.0, 0.0004, 0.0])
        d = metric(self.y, shift)
        self.assertAlmostEqual(d["force_mN"], 5.0)
        self.assertAlmostEqual(d["moment_mNm"], 0.4)
        self.assertAlmostEqual(d["change_mN"], 0.0)
        self.assertEqual(metric(self.y, self.y * np.nan)["failed"], 1)

    def test_decisions(self):
        rows = [
            {
                "trial": k,
                "schedule": b,
                "method": m,
                "failed": 0,
                **dict.fromkeys(FIELDS, 10.0 if m == "phase_joint" else 25.0),
            }
            for k in KEYS
            for b in VIEW
            for m in METHODS
        ]
        val = summarize(rows)[0]["decisions"]
        self.assertTrue(val["profile"]["passed"])
        self.assertFalse(val["timing"]["passed"])
        self.assertFalse(val["selection"]["passed"])
        rows[0]["failed"] = 1
        self.assertFalse(summarize(rows)[0]["decisions"]["profile"]["passed"])
        for incomplete in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                summarize(incomplete)

    def test_overlap(self):
        x = synthetic(5000)
        check = check_repeats({"train0": x[0], "held": np.roll(x[0], 177, axis=0)})
        self.assertGreater(check["shared_windows"], 0)
        y = np.roll(x[0], 177, axis=0)
        y[:, :6] += np.arange(1, 7) * 0.01
        suspect = check_repeats({"train0": x[0], "held": y})
        self.assertEqual(suspect["shared_windows"], 0)
        self.assertEqual(suspect["flag_count"], 1)

    def test_phase_audit(self):
        wave = np.array([0.0, 1.0, 0.0, 1.0, 2.0, 3.0])
        pos, result = waveform(wave, np.roll(wave, -2))
        self.assertEqual(pos, 2)
        self.assertEqual(result["minimum_deg"], 0)
        self.assertGreater(result["operational_deg"], 1.0)
        rng = np.random.default_rng(70)
        for _ in range(12):
            a, b = rng.normal(size=(2, 86))
            lower = min(abs(np.roll(a, i) - b).max() for i in range(len(a)))
            self.assertAlmostEqual(waveform(a, b)[1]["minimum_deg"], lower)

    def test_mass_blind(self):
        y = self.y[:12]
        p = self.lib.profiles(self.u)
        a, b = [forecast(p, m, np.arange(12), y) for m in (10, 15)]
        np.testing.assert_array_equal(a["phase_blind"], b["phase_blind"])
        self.assertGreater(abs(a["phase_joint"] - b["phase_joint"]).max(), 1e-10)


if __name__ == "__main__":
    unittest.main()
