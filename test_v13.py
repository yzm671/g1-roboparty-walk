import unittest
import numpy as np
from v13_audit import rotate, angle
from v13_control import cutoff, support_yaw
from v13_balance import polygon_gap
from v13_retarget import project, smooth_shift
from v13_command import features
from v13_check import demand


class TestAxes(unittest.TestCase):
    def test_com_force(self):
        z = np.zeros(3)
        p = np.array([0.1, 0.0, 0.7])
        np.testing.assert_allclose(demand(30, p, p, z, z), [0.0, 0.0])
        f = demand(30, p, z, z, z)
        self.assertGreater(f[0], 0)
        self.assertAlmostEqual(f[1], 0)
        self.assertLessEqual(np.linalg.norm(demand(30, p, z, p, -p)), 30 * 0.16 * 9.81 + 1e-10)

    def test_features(self):
        q = np.zeros((201, 36))
        q[10, 7] = 0.01
        q[10, 0] = 0.03
        v = np.zeros_like(q)
        v[10, 1] = 0.2
        o = features(q, v, list(range(7, 36)), 10, np.pi / 2)
        np.testing.assert_allclose(o[151:157], [0.0, -0.1, 0.0, 0.0, 0.2, 0.0], atol=1e-6)
        np.testing.assert_array_equal(o[58:151], 0)
        self.assertAlmostEqual(o[0], 0.01)
        self.assertAlmostEqual(o[167], -0.2)
        self.assertTrue(np.isfinite(features(q, v, list(range(7, 36)), 200, 0.1)).all())

    def test_fixed_endpoints(self):
        c = np.zeros((40, 2))
        c[10:30, 1] = 1.0
        shift = smooth_shift(c, 0.75)
        np.testing.assert_array_equal(shift[[0, 1, -2, -1]], 0.0)
        self.assertLessEqual(abs(shift).max(), 0.040001)
        self.assertGreater(shift[21, 1], 0.0)

    def test_project(self):
        pts = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(project([0.75, -1.0], pts), [0.75, 0.0])

    def test_polygon(self):
        pts = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        self.assertEqual(polygon_gap([0.5, 0.5], pts), 0.0)
        self.assertAlmostEqual(polygon_gap([1.3, 1.4], pts), 0.5)
        self.assertAlmostEqual(polygon_gap([1.2, 0.5], pts), 0.2)

    def test_support(self):
        np.testing.assert_array_equal(
            support_yaw(type("Model", (), {"nv": 35}), None, [0, 1], [0, 19], None, 50.0), np.zeros(29)
        )

    def test_phase_cutoff(self):
        e = dict(stop=176, k=182)
        self.assertEqual(cutoff(e, False), 176)
        self.assertEqual(cutoff(e, True), 183)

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
