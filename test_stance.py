import unittest
import torch
from stance import StanceDistance, loaded_velocity


class TestStance(unittest.TestCase):
    def test_threshold_and_history(self):
        tracker = StanceDistance(2, "cpu")
        force = torch.tensor([[20.0, 19.99], [120.0, 100.0]])
        speed = torch.full_like(force, 0.1)
        for _ in range(4):
            self.assertEqual(tracker.step(force, speed).sum().item(), 0)
        tracker.reset([1])
        torch.testing.assert_close(tracker.step(force, speed), torch.tensor([[0.008, 0.0], [0.0, 0.0]]))
        torch.testing.assert_close(tracker.step(force, speed), torch.tensor([[0.002, 0.0], [0.0, 0.0]]))
        tracker.step(force * 0, speed)
        self.assertEqual(tracker.path.sum().item(), 0.0)

    def test_rolling_and_unloaded_spheres(self):
        force = torch.tensor([[[25.0, 25.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])
        vec = torch.tensor([[[[0.1, 0.0], [-0.1, 0.0], [1.0, 1.0], [1.0, 1.0]]] * 2])
        total, speed = loaded_velocity(force, vec)
        torch.testing.assert_close(total, torch.tensor([[50.0, 0.0]]))
        self.assertEqual(speed.sum().item(), 0.0)
        force[0, 0, 1] = 75.0
        self.assertAlmostEqual(loaded_velocity(force, vec)[1][0, 0].item(), 0.05, places=6)

    def test_matches_independent_integral(self):
        import numpy as np

        tracker = StanceDistance(1, "cpu")
        samples = [0.2, 0.05, 0.15, None, 0.18, 0.03, 0.09, 0.21, 0.15, 0.17, None, 0.4]
        values = []
        for x in samples:
            f = torch.full((1, 2), 0.0 if x is None else 20.0)
            values.append(float(tracker.step(f, torch.full_like(f, x or 0.0))[0, 0]))
        self.assertAlmostEqual(sum(values), float(np.trapezoid(samples[4:10], dx=0.02)), places=6)
