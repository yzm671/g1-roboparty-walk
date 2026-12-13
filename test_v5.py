import unittest

import numpy as np
import torch

from monitor import include_turns
from stance import StanceDistance
from v5 import clip_index, playback_preview, support_cost, tracking, velocity_preview, widen_from_1300


class V5Test(unittest.TestCase):
    def test_preview_frames_and_rotation(self):
        index = torch.arange(402)
        velocity = torch.randn((402, 3), generator=torch.Generator().manual_seed(43))
        yaw = index.float() * 0.04
        preview = velocity_preview(velocity, index, yaw)
        expected = np.array(
            [
                playback_preview(
                    velocity.numpy()[i // 201 * 201 : (i // 201 + 1) * 201], i % 201, float(yaw[i])
                )
                for i in range(402)
            ]
        )
        np.testing.assert_allclose(preview.numpy(), expected, atol=1e-6)
        self.assertFalse(preview[[200, 401]].any())
        self.assertFalse(velocity_preview(torch.ones_like(velocity), index, yaw).any())
        self.assertEqual(clip_index(index[[0, 199, 200, 401]], 1).tolist(), [1, 200, 200, 401])

    def test_turn_and_finish(self):
        velocity = torch.zeros(402, 2)
        velocity[:100, 0] = 1
        velocity[100:201, 0] = -1
        velocity[201:, 0] = 1
        k = torch.tensor([0, 80, 200])
        zero = torch.zeros(3, 2)

        def at(dp=zero, dv=zero):
            return tracking(dp, dv, torch.zeros(3), velocity, k)

        ideal, turn, finish = at()
        self.assertEqual(turn.tolist(), [0, 1, 0])
        self.assertEqual(finish.tolist(), [0, 0, 1])
        drift = ideal - at(dp=zero + 0.05)[0]
        lag = ideal - at(dv=zero + 0.35)[0]
        self.assertTrue((drift > 0).all() and drift[-1] > drift[0] and lag[1] > lag[0])
        self.assertTrue((ideal <= 2.041).all())

    def test_charge_new_excess_once(self):
        stance = StanceDistance(1, "cpu")
        excess = []
        for _ in range(7):
            ds = stance.step(torch.tensor([[20.0, 19.9]]), torch.full((1, 2), 0.2))
            cost, extra = support_cost(ds, stance.path)
            self.assertEqual(float(extra[0, 1]), 0)
            excess.append(float(extra[0, 0]))
            self.assertTrue((cost >= 0).all())
        np.testing.assert_allclose(excess, [0, 0, 0, 0, 0.001, 0.004, 0.004], atol=1e-7)
        ds = stance.step(torch.zeros(1, 2), torch.ones(1, 2))
        self.assertEqual(float(support_cost(ds, stance.path)[0]), 0)

    def test_migration(self):
        states = {i: {} for i in range(17)}
        source = {"iter": 1300, "optimizer_state_dict": {"state": states}}
        for name, n, slot in (("actor", 167, 1), ("critic", 305, 9)):
            w = torch.rand(512, n)
            source[name + "_state_dict"] = {"mlp.0.weight": w}
            states[slot] = dict(step=torch.tensor(26020), exp_avg=w, exp_avg_sq=w.square())
        before = source["actor_state_dict"]["mlp.0.weight"]
        widen_from_1300(source)
        after = source["actor_state_dict"]["mlp.0.weight"]
        x = torch.rand(32, 171)
        torch.testing.assert_close(x @ after.T, x[:, :167] @ before.T)
        self.assertFalse(states[9]["exp_avg_sq"][:, 305:].any())
        with self.assertRaises(AssertionError):
            widen_from_1300(source)

    def test_no_credit_for_incomplete_turns(self):
        entry = dict(score=0.9, all_pass=True)
        turns = dict(
            summary=dict(total=3, passed=2, measured=2, mean_abs_lag_s=None),
            results={i: dict(success=False, steps=20) for i in range(3)},
        )
        include_turns(entry, turns)
        self.assertFalse(entry["all_pass"])
        self.assertLess(entry["score"], 0.5)
