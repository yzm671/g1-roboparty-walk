import unittest
import torch
from physics_slip import StepIntegral


class TestStepIntegral(unittest.TestCase):
    def cost(self, forces, speeds, excess=0.0, scale=1.0):
        m = StepIntegral(1, "cpu", 0.005, 4, scale)
        m.begin()
        for f, v in zip(forces, speeds, strict=True):
            force = torch.tensor([[float(f), 0.0]])
            vel = torch.tensor([[float(v), 0.0]])
            m.sample(force, vel)
        return m.finish(force, vel, vel * 0, torch.tensor([[excess, 0.0]])).item()

    def test_endpoint_alias(self):
        self.assertAlmostEqual(self.cost([100] * 4, [2, 1, 1, 0]), 10.0, places=5)
        self.assertEqual(self.cost([100] * 4, [0] * 4), 0.0)
        self.assertAlmostEqual(self.cost([100] * 4, [3, 2, 2, 1]), 20.0, places=5)

    def test_calibration_preserves_excess(self):
        from physics_slip import BASE_SCALE

        self.assertAlmostEqual(
            self.cost([100] * 4, [1] * 4, 0.004, BASE_SCALE), 10 * BASE_SCALE + 1.5, places=5
        )

    def test_load_threshold_and_excess(self):
        self.assertAlmostEqual(self.cost([20, 19, 0, 80], [1, 9, 8, 1], 0.004), 6.5, places=5)

    def test_sample_count_and_reset(self):
        m = StepIntegral(1, "cpu", 0.005, 4)
        z = torch.zeros(1, 2)
        m.begin()
        with self.assertRaises(AssertionError):
            m.finish(z, z, z, z)
        for _ in range(4):
            m.sample(z + 100, z + 1)
        m.finish(z + 100, z + 1, z, z)
        m.begin()
        self.assertFalse(m.ds.any())
        with self.assertRaises(AssertionError):
            m.begin()
