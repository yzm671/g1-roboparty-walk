import unittest
import numpy as np
from v13_audit import rotate, angle


class TestAxes(unittest.TestCase):
    def test_axes(self):
        v = np.array([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose(
            rotate(v, np.array([0.0, np.pi / 2])), [[1.0, 0.0], [1.0, 0.0]], atol=1e-12
        )
        self.assertAlmostEqual(angle(-np.pi * 2 + 0.03), 0.03)

    def test_invariance(self):
        v = np.array([0.3, 0.04])
        np.testing.assert_allclose(rotate(rotate(v, -0.5), 0.7), rotate(v, 0.2))

    def test_yaw_can_change_sign(self):
        v = np.array([0.3, 0.04])
        self.assertLess(rotate(v, 0.5)[1], 0.0)
        self.assertGreater(rotate(v, 0.0)[1], 0.0)
