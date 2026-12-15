import unittest
import torch
import numpy as np
from v8 import FRAMES, Curriculum, targets, events, spacing, objective
from v7_event import local_spacing


class TestCrossing(unittest.TestCase):
    def test_pose(self):
        yaw = torch.linspace(-3.0, 3.0, 17)
        zero = torch.zeros_like(yaw)
        q = torch.stack((zero, zero, (yaw / 2).sin(), (yaw / 2).cos()), 1)
        left = torch.stack((5 + 0.4 * yaw, 6 - 0.19 * yaw, zero), 1)
        right = torch.tensor([5.0, 6.0, 1.0]).expand_as(left)
        actual = spacing(left, right, q)
        np.testing.assert_allclose(
            actual.numpy(), local_spacing(left.numpy(), right.numpy(), yaw.numpy()), atol=1.0e-6
        )
        torch.testing.assert_close(actual, spacing(left, right, -q))

    def test_events(self):
        x = np.ones((3, FRAMES, 2))
        x[0, 10:22, 1] = -0.2
        x[1, 90, 1] = -0.04
        x[1, 100:112, 1] = -0.3
        x[2, 196:, 1] = -0.12
        self.assertEqual(events(x), [[2, 196, 200, 196, 1]])
        y = targets(torch.tensor(x.reshape(-1, 2)), events(x))
        self.assertEqual(int(y[:, 2].sum()), 25)
        self.assertEqual(int(y[:, 3].sum()), 5)

    def test_order(self):
        target = torch.tensor([[0.36, -0.2, 1.0, 1.0]]).repeat(4, 1)
        actual = torch.tensor([[0.36, -0.2], [0.36, 0.11], [-0.36, -0.2], [0.36, -0.4]])
        reward, _ = objective(actual, target)
        self.assertEqual(reward[0].item(), 1)
        self.assertTrue(torch.all(reward[0] > reward[1:]))
        torch.testing.assert_close(
            reward,
            objective(-actual * torch.tensor([1.0, -1.0]), target * torch.tensor([-1.0, 1.0, 1.0, -1.0]))[0],
        )
        target[:, 2] = 0
        self.assertEqual(float(objective(actual, target)[0].sum()), 0)

    def test_curriculum(self):
        ref = torch.ones((65, FRAMES, 2))
        ref[:13, 40:60, 1] = -0.21
        ref[3:13, :, 0] = -1.0
        c = Curriculum(ref.flatten(0, 1), 6)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(43)
            for i, lead in enumerate((5, 10, 20)):
                c.steps = 48 * i
                source = torch.arange(4096) % 65
                clips, phases = c.sample(source, torch.zeros_like(source), True)
                self.assertEqual(len(clips.unique()), 65)
                self.assertEqual(int((phases == 40 - lead).sum()), 1024)
                self.assertTrue(bool((clips[phases > 0] < 13).all()))
                self.assertTrue(bool((c.draws[i] > 380).all()))
        # The first negative reference frame is charged only after stepping into it.
        r = c.reward(ref[0, 40:41], torch.tensor([39]))
        self.assertEqual(r.item(), 1.0)
        self.assertEqual(int(c.stats[2]), 1)
        self.assertEqual(c.reward(ref[0, 40:41], torch.tensor([200])).item(), 0)
