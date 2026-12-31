"""Missing and late addressed observations. Test against a direct smaller regression."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from benchmarks.io import read
from experiments.sweep.packet import prior, training
from forge import delivery as d
from forge.capture import Capture
from forge.lab import csv_write
from forge.readout import covariance, fit_family
from forge.scan import forecast, program
from forge.sources import ROOT
from forge.stream import compile_model, frames
from scripts.stream_check import BINARY, transmit


class Delivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        doc = read(ROOT / "web/scan.json")
        cls.y = np.array(doc.pop("observation"))
        cls.t, cls.h = program(doc)
        cls.k = cls.h.plan.k
        cls.n = len(cls.y)
        cls.z = cls.y[cls.h.plan.index(cls.t)]
        cls.rng = np.random.default_rng(3496)
        cls.pilots = [
            np.cumsum(cls.rng.normal(0.0, 0.001, cls.y.shape), axis=0) for _ in range(3)
        ]
        for a in cls.pilots:
            a[:2] = 0.0
        cls.p = d.precision(cls.pilots, cls.h.plan)
        doc["scan"]["precision"] = cls.p.tolist()
        cls.doc = doc
        cls.base = forecast(doc)
        cls.time = np.arange(3, len(cls.y))

    def log(self, a=None):
        arrivals = np.array(self.time if a is None else a)
        return d.Deliveries(arrivals, np.where((arrivals >= 0)[:, None], self.z, 0.0))

    def jitter(self):
        a = self.time + self.rng.integers(0, 6, size=len(self.time))
        a[::5] = -1
        a[45:116] = -1
        a[a >= self.n] = -1
        a[4] = self.time[4] + 9 * self.k
        return self.log(a)

    def test_direct_restricted_regression(self):
        k = self.k
        transform = d.transform(k)
        inv = np.linalg.inv(transform)
        step = np.array([0.001, 0.0015, 0.0025, 0.0035]).repeat(3 * k)
        trig = [self.t] * len(self.pilots)
        for sd in (0.0, 0.003):
            p = d.precision(self.pilots, self.h.plan, sd)
            gain = fit_family(trig, self.pilots, self.h.rest, [sd])[sd]
            raw = self.rng.normal(0.0, 0.01, (k * 4, 12 * k))
            missing = np.repeat(self.rng.random((k * 4, 4 * k)) < 0.45, 3, axis=-1)
            raw[missing] = 0
            v = d.restrict(raw, missing, p) @ transform
            for tick in range(len(raw)):
                j = tick % k
                age, sites = gain.plan.phase(j)
                x, y = training(self.pilots, age, sites)
                # Fit raw-coordinate regression from scratch on observed columns.
                design = x @ inv
                reg = inv.T @ np.diag(step**2) @ inv
                gram = design.T @ design / len(design) + reg
                gram += sd**2 * inv.T @ covariance(age, [self.n] * len(trig)) @ inv
                rhs = design.T @ y / len(design) + reg @ transform @ prior(
                    self.t, age, sites, gain.rest
                )
                keep = ~missing[tick]
                smaller = np.linalg.solve(gram[np.ix_(keep, keep)], rhs[keep])
                np.testing.assert_allclose(
                    v[tick] @ gain.coef[j],
                    raw[tick, keep] @ smaller,
                    atol=1e-11,
                    rtol=1e-10,
                )

    def test_complete_and_empty_packets(self):
        a, base, info = d.run(self.doc, self.log())
        np.testing.assert_allclose(
            a[3:], forecast(self.doc, self.z)[3:], atol=1e-12, rtol=0
        )
        self.assertEqual(info["partial_ticks"], 0)
        self.assertEqual(info["used_packets"], len(self.z))
        b, _, never = d.run(self.doc, self.log(np.full_like(self.time, -1)))
        np.testing.assert_array_equal(b, base)
        # No reading has arrived on tick 2, including in a complete log.
        np.testing.assert_array_equal(a[:3], b[:3])
        np.testing.assert_array_equal(a[:3], base[:3])
        self.assertIsNone(never["first_tick_with_data"])
        self.assertEqual(never["grips_only_ticks"], self.n - 2)

    def test_confirmation_remains_separate(self):
        package = deepcopy(self.doc)
        package["observation"] = self.y.tolist()
        with self.assertRaises(ValueError):
            d.run(package, self.jitter())
        package = deepcopy(self.doc)
        del package["scan"]["precision"]
        with self.assertRaises(ValueError):
            d.run(package, self.log())
        packet = self.jitter()
        reference = Capture(
            "Test",
            self.t.chains,
            self.t.fixed,
            self.t.dt,
            self.y,
            {"kind": "synthetic"},
        )
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "out.csv"
            csv_write(file, d.run(self.doc, packet)[0], self.t.dt)
            content = file.read_bytes()
            result = d.assess(self.doc, packet, content, reference)
            with self.assertRaises(ValueError):
                d.assess(self.doc, self.log(), content, reference)
        self.assertEqual(result["scored"], self.doc["scan"]["score_ids"])
        self.assertEqual(result["sensor_reference_mean_mm"], 0.0)
        self.assertGreater(result["delivery"]["expired"], 0)

    def test_different_acquisition_and_arrival(self):
        arrival = self.time.copy()
        arrival[40] = 47
        a = self.log(arrival)
        b = self.log(arrival)
        b.xyz[40, 0] += 0.04
        one, _, _ = d.run(self.doc, a)
        two, _, _ = d.run(self.doc, b)
        np.testing.assert_array_equal(one[:47], two[:47])
        self.assertGreater(np.abs(one[47:] - two[47:]).max(), 1e-5)
        delayed = self.jitter()
        t = 142
        short = deepcopy(delayed)
        erase = short.arrival >= t
        short.xyz[erase] = 0
        short.arrival[erase] = -1
        earlier, _, _ = d.run(self.doc, short)
        full, _, _ = d.run(self.doc, delayed)
        np.testing.assert_allclose(earlier[:t], full[:t], atol=1e-13, rtol=0)
        self.assertGreater(np.abs(earlier[t:] - full[t:]).max(), 1e-4)
        np.testing.assert_array_equal(full[:, self.t.fixed], self.base[:, self.t.fixed])
        alternative = deepcopy(self.doc)
        for pose in alternative["trial"]["driver"][t:]:
            for grip in self.t.fixed:
                pose[grip][1] += 0.005
        np.testing.assert_allclose(
            d.run(alternative, delayed)[0][:t], full[:t], atol=1e-12, rtol=0
        )
        self.assertEqual(
            compile_model(alternative, with_gaps=True),
            compile_model(self.doc, with_gaps=True),
        )

    def test_expired_never_changes_state(self):
        a = self.time.copy()
        a[0] = 3 + 9 * self.k
        b = a.copy()
        b[0] = -1
        np.testing.assert_array_equal(
            d.run(self.doc, self.log(a))[0], d.run(self.doc, self.log(b))[0]
        )

    def test_validate_arrivals_and_precision(self):
        a, b = self.h.plan.order[:2]

        def parse(s):
            return d.parse(self.doc, (",".join(d.HEADER) + "\n" + s).encode())

        row = f"5,2,{a},.1,.2,.3\n"
        z = parse(f"5,3,{b},0,0,0\n" + row)
        self.assertEqual(z.arrival.tolist()[:3], [5, 5, -1])
        for s in (
            row * 2,
            row + f"4,3,{b},0,0,0\n",
            row.replace("5,", "2,"),
            row.replace(".1", "nan"),
            row.replace(".1", ""),
            row.replace(".1", "120"),
            row.replace(f",{a},", f",{b},"),
            row.replace("5,", f"{self.n},"),
            "frame,id,x,y,z\n",
        ):
            with self.assertRaises(ValueError):
                parse(s)
        for w in (
            np.ones_like(self.p),
            self.p * 0,
            self.p[:, 1:],
            self.p * float("nan"),
        ):
            with self.assertRaises(ValueError):
                d.validate(w, self.k)
        z.xyz[-1] = 1.0
        with self.assertRaises(ValueError):
            z.check(self.n)

    @unittest.skipUnless(BINARY.exists(), "make -f native/stream.mk")
    def test_pipe_withholds_each_next_line(self):
        for z in (self.log(), self.jitter(), self.log(np.full_like(self.time, -1))):
            reply = transmit(self.doc, arrivals=z)
            self.assertLess(reply["peak_gap_m"], 1e-8)

    def test_unpredicted_site_on_all_addresses(self):
        from scripts import lost_site as study

        gain = fit_family([self.t] * len(self.pilots), self.pilots, self.h.rest, [0.0])[
            0.0
        ]
        for j in range(self.k):
            arm = study.fit_controls(self.t, self.pilots, gain, j)
            r = study.remove(self.z, self.k, j)
            out, delta = study.compare(self.t, gain, self.p, arm, self.base, r)
            self.assertLess(delta, 1.0e-9)
            self.assertEqual(set(out), set(study.RULES))
            hidden = self.z.copy()
            hidden[j :: self.k] += 12.0
            check = study.remove(hidden, self.k, j)
            np.testing.assert_array_equal(r.xyz, check.xyz)
            self.assertTrue(np.all(r.arrival[j :: self.k] == -1))

    def test_duplicate_calibration_window(self):
        def sample(y):
            return Capture(
                "Test", self.t.chains, self.t.fixed, self.t.dt, y, {"kind": "synthetic"}
            )

        target = sample(self.y)
        group = []
        for j in range(8):
            v = self.y.copy()
            v[:, 3, 2] += (j + 1) * 1.0e-5
            group.append(sample(v))
        self.assertEqual(len(d.independent(group, target)), 8)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            d.independent(group[:-1] + [group[0]], target)
        clone = self.y.copy()
        clone[25:, 3, 1] += 0.002
        with self.assertRaisesRegex(ValueError, "Shared 25-frame"):
            d.independent(group[:-1] + [sample(clone)], target)

    def test_holding_and_interpolation_require_arrival(self):
        from scripts.delivery_stress import temporal

        a = self.jitter()
        f = 93
        b = deepcopy(a)
        b.xyz[b.arrival >= f] += 0.05
        x, y = (d.history(self.t, self.h, self.base, q) for q in (a, b))
        for p, q in zip(
            temporal(self.t, self.h, self.base, a, x),
            temporal(self.t, self.h, self.base, b, y),
            strict=True,
        ):
            np.testing.assert_array_equal(p[:f], q[:f])
            self.assertGreater(abs(p[f:] - q[f:]).max(), 0.02)

    @unittest.skipUnless(BINARY.exists(), "make -f native/stream.mk")
    def test_wrong_arrival_is_fatal_before_next_output(self):
        data = list(frames(self.doc, arrivals=self.log()))
        with tempfile.TemporaryDirectory() as directory:
            f = Path(directory) / "sensor.rfs"
            f.write_text(compile_model(self.doc, with_gaps=True))
            for i, num in [(13, "2"), (14, "3"), (15, "0"), (16, "nan")]:
                row = data[1].split()
                row[i] = num
                p = subprocess.run(
                    [BINARY, f],
                    capture_output=True,
                    check=False,
                    text=True,
                    input=data[0] + " ".join(row) + "\n",
                )
                self.assertNotEqual(p.returncode, 0)
                self.assertEqual(len(p.stdout.splitlines()), 4)
            again = data[2].split()[:13] + data[1].split()[13:]
            p = subprocess.run(
                [BINARY, f],
                capture_output=True,
                check=False,
                text=True,
                input="".join(data[:2]) + " ".join(again) + "\n",
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("duplicate", p.stderr)


if __name__ == "__main__":
    unittest.main()
