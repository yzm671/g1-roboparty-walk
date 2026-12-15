import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation as R
from v11_entry import FACTORS, design, mix, heading


def state(yaw, shift):
    q = R.from_euler("ZYX", [yaw, 0.1, 0.2]).as_quat()
    return SimpleNamespace(
        qpos=np.r_[shift, 0, 0.74, q[[3, 0, 1, 2]], np.zeros(29) + shift],
        qvel=np.r_[1.0, 0.0, np.zeros(33) + shift],
    )


class TestEntry(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(design())), 64)
        self.assertEqual(design()[-1], FACTORS)

    def test_heading(self):
        a, b = state(0.0, 1), state(np.pi / 2, 2)
        q, v = mix(a, b, ["heading"])
        np.testing.assert_allclose(v[:3], [0, 1, 1], atol=1e-12)
        np.testing.assert_allclose(q[:3], a.qpos[:3])
        self.assertAlmostEqual(heading(SimpleNamespace(qpos=q)), heading(b))
        np.testing.assert_array_equal(q[7:], a.qpos[7:])

    def test_endpoints(self):
        a, b = state(-2.4, 3), state(2.9, 2)
        for factors, x in [((), a), (FACTORS, b)]:
            q, v = mix(a, b, factors)
            np.testing.assert_array_equal(q, x.qpos)
            np.testing.assert_array_equal(v, x.qvel)
