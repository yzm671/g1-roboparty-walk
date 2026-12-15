import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation as R
from v11_entry import FACTORS, design, mix, heading
from v11_transfer import demand, support
from v11_release import split_slip
from v11_phase import phases
from v11_forefoot import ankle_step


class TestTransfer(unittest.TestCase):
    def test_only_raise(self):
        for jac in [-0.12, 0.12]:
            self.assertAlmostEqual(ankle_step(jac, 0.012) * jac, 0.012)
            self.assertAlmostEqual(abs(ankle_step(jac, 0.12)), 0.22)
            self.assertEqual(ankle_step(jac, -0.01), 0)
        self.assertEqual(ankle_step(0.0, 0.1), 0)

    def test_phase_uses_reference(self):
        e = dict(begin=20, stop=26, start=23, k=27)
        s = np.zeros(40)
        s[20:26] = [1.1, 1.4, 2.0, 1.0, 0.8, 0.4]
        self.assertEqual(phases(s, e), [3, 20, 22, 24, 26, 32])

    def test_load_on_arrival(self):
        f = np.full((20, 2), 20.0)
        f[:5, 1] = 0
        v = (f >= 20).astype(float)
        row = split_slip(f, v, [False, True], 1)
        self.assertAlmostEqual(row["swing_cm"], 3.0)
        self.assertAlmostEqual(row["double_cm"], 3.0)
        self.assertAlmostEqual(row["after_touch_cm"], 1.0)
        self.assertAlmostEqual(row["already_loaded_cm"], 2.0)
        self.assertEqual(row["ms_under_load"], 30)

    def test_axis_and_cap(self):
        v = np.array([0.0, 0.0, 2.0])
        goal = np.array([-2.0, 1.0])
        np.testing.assert_array_equal(demand(v, goal, 0.0, "off", 30), np.zeros(2))
        np.testing.assert_allclose(
            demand(v, goal, np.pi / 2, "lateral", 30), [-0.16 * 30 * 9.81, 0], atol=1.0e-10
        )
        self.assertLessEqual(np.linalg.norm(demand(v, goal, 0, "both", 30)), 0.16 * 30 * 9.81 + 1.0e-10)

    def test_unloaded(self):
        np.testing.assert_array_equal(support(None, None, [1, 2], None, [13, 19], np.ones(2)), np.zeros(29))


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
