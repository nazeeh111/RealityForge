"""Independent constraints on a pinned elastica reference, not empirical scores."""

import unittest

import numpy as np

from experiments.elastica import curve


class Elastica(unittest.TestCase):
    def test_equal_length_and_pins(self):
        nodes = np.linspace(0, 1, 1025)
        r = np.array([1.0, 0.91, 0.56, 0.39])
        x = curve.half_wave(r, nodes)
        np.testing.assert_allclose(
            x[:, :, 0] + x[:, ::-1, 0],
            np.broadcast_to(r[:, None], x[:, :, 0].shape),
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(x[:, :, 1], x[:, ::-1, 1], atol=1e-13, rtol=0)
        np.testing.assert_allclose(x[:, [0, -1], 1], 0.0, atol=1e-13)
        np.testing.assert_allclose(x[:, -1, 0], r, atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            x, curve.half_wave(r, nodes, order=64), atol=1.0e-12, rtol=0
        )
        tang = np.diff(x, axis=1) * 1024
        np.testing.assert_allclose(
            np.linalg.norm(tang, axis=2), 1.0, rtol=0, atol=2.0e-6
        )
        # In arc coordinates, theta'' + c sin(theta) = 0. Test the
        # spatial constancy of c without using the amplitude or load.
        theta = np.arctan2(tang[1:, :, 1], tang[1:, :, 0])
        second = np.diff(theta, n=2, axis=1) * 1024.0**2
        force = -second / np.sin(theta[:, 1:-1])
        self.assertGreater(force.min(), 9.0)
        np.testing.assert_allclose(
            force,
            np.broadcast_to(force.mean(axis=1, keepdims=True), force.shape),
            rtol=1.0e-5,
        )
        with self.assertRaises(ValueError):
            curve.half_wave([0.3], nodes)

    def test_equal_control_budget(self):
        r = np.linspace(0.38, 1.0, 41)
        x = curve.cosine(r, 15)
        np.testing.assert_allclose(x[:, -1, 0], r, rtol=0, atol=2.0e-14)
        np.testing.assert_allclose(x[:, -1, 1], 0.0, rtol=0, atol=2.0e-14)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(x, axis=1), axis=2), 1 / 15.0, rtol=0, atol=1.0e-13
        )
