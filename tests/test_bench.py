"""A fitted response export cannot serialize an unseen sensor suffix."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from forge.bench import (
    HEADER,
    LAWS,
    Receiver,
    compile_response,
    encoded,
    profiles,
    read_capture,
    replay,
    session,
)
from forge.wrench import baseline
from scripts.force_lab import page


def data():
    """Produce original smooth commands with separate simulated observations."""
    rng = np.random.default_rng(25)
    periods = []
    u = 27.0 * np.sin(np.arange(5000) * 0.013) + 6 * np.cos(np.arange(5000) * 0.024)
    for i in range(5):
        angle = np.roll(u, i * 190)
        sensor = rng.normal(size=(5000, 6)) * 0.0003
        sensor[:, 2] -= 0.16 + angle**2 * 0.0001 + i * angle * 0.0004
        sensor[:, 4] += np.sin(angle * 0.05) * 0.005
        periods.append(np.column_stack([sensor, angle]))
    return np.array(periods)


class Response(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.periods = data()
        cls.doc = session(cls.periods[:4], cls.periods[4], 10, "Synthetic example")
        cls.model = compile_response(cls.doc, "bank", "uniform")

    def test_response(self):
        for law in LAWS:
            spec = compile_response(self.doc, law, "uniform")
            controller = Receiver(json.loads(encoded(spec)))
            stream = [controller.step(u) for u in self.doc["angle"]]
            self.assertTrue(all(x is None for x in stream[:1000]))
            ix = self.doc["schedules"]["uniform"]
            expected = baseline(
                profiles(self.doc, law), 10, ix, self.doc["observed"][ix], "joint"
            )
            np.testing.assert_allclose(
                np.array(stream[1000:]), expected[1000:], atol=1.0e-11, rtol=1.0e-10
            )
        with self.assertRaises(ValueError):
            compile_response(self.doc, "phase", "first")

    def test_compiled_prefix(self):
        altered = {
            **self.doc,
            "observed": self.doc["observed"].copy(),
            "angle": self.doc["angle"].copy(),
        }
        altered["observed"][1000:] += 40.0
        altered["angle"][1000:] += 11.0
        altered["observed"][142] += 11.0
        self.assertEqual(self.model, compile_response(altered, "bank", "uniform"))
        self.assertNotEqual(
            self.model, compile_response(altered, "bank", "uniform", [142])
        )
        self.assertFalse({"observed", "phase", "commands", "angle"} & set(self.model))
        with self.assertRaises(ValueError):
            compile_response(altered, "bank", "uniform", [1000])
        with self.assertRaises(ValueError):
            compile_response(altered, "bank", "uniform", [0])
        with self.assertRaises(ValueError):
            Receiver({**self.model, "dt": 0.01})
        with self.assertRaises(ValueError):
            Receiver(self.model).step(90.0)

    def test_io(self):
        src = io.StringIO("angle_deg\n" + "\n".join(str(x) for x in self.doc["angle"]))
        dst = io.StringIO()
        replay(self.model, src, dst)
        output = dst.getvalue().splitlines()
        self.assertEqual(len(output), 4001)
        self.assertTrue(output[1].startswith("1000,"))
        self.assertTrue(output[-1].startswith("4999,"))
        with self.assertRaises(ValueError):
            replay(self.model, io.StringIO("angle_deg\n15\n3\n"), io.StringIO())
        with tempfile.TemporaryDirectory() as target:
            dest = Path(target) / "test.csv"
            with dest.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(HEADER)
                writer.writerows(
                    [
                        [u, *x]
                        for x, u in zip(
                            self.doc["observed"], self.doc["angle"], strict=True
                        )
                    ]
                )
            np.testing.assert_array_equal(read_capture(dest), self.periods[-1])
        with self.assertRaises(ValueError):
            session(self.periods[:4], self.periods[2], 10, "Repeated")

    def test_portability(self):
        html = page({**self.doc, "label": "</script><b>text</b>"})
        self.assertNotIn("script src=", html)
        self.assertNotIn("url(../", html)
        self.assertNotIn("</script><b>text", html)
        self.assertIn("window.RF_BENCH", html)
        self.assertIn("SIL OPEN FONT LICENSE", html.upper())
        self.assertNotIn("http://localhost", html)


if __name__ == "__main__":
    unittest.main()
