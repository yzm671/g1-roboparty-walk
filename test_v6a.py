from pathlib import Path
import unittest

import torch

from stance import StanceDistance
from v5 import support_cost
from v6_cost import paired_cost, ramp_increment
from v6a_run import PROFILE, make_command, validate_pair


class V6Test(unittest.TestCase):
    def test_integral_and_isolated_impact(self):
        d = torch.tensor([0.0, 0.005, 0.010, 0.015, 0.020, 0.023, 0.070])
        torch.testing.assert_close(
            ramp_increment(d, d),
            torch.tensor([0.0, 0.0, 0.0, 0.00125, 0.005, 0.008, 0.010]),
            atol=1e-7,
            rtol=0,
        )
        self.assertFalse(ramp_increment(torch.zeros_like(d), d).any())

    def test_control_exact_and_contact_reset(self):
        stance = StanceDistance(1, "cpu")
        total = 0.0
        for i in range(7):
            ds = stance.step(torch.tensor([[20.0, 19.9]]), torch.full((1, 2), 0.2))
            original, _ = support_cost(ds, stance.path)
            a, left = paired_cost(original, ds, stance.path, "A")
            b, right = paired_cost(original, ds, stance.path, "B")
            self.assertTrue(torch.equal(original, a) and torch.equal(left, right))
            self.assertEqual(float(left[0, 1]), 0)
            self.assertTrue(bool(b >= a))
            self.assertEqual(bool(b > a), i >= 4)
            total += float(b - a) * 0.002
        # 24 mm walked. Integrated extra is 5 mm in the ramp plus 4 mm beyond.
        self.assertAlmostEqual(total, 0.009, places=7)
        for _ in range(3):
            ds = stance.step(torch.zeros(1, 2), torch.ones(1, 2))
            self.assertEqual(float(paired_cost(support_cost(ds, stance.path)[0], ds, stance.path, "B")[0]), 0)
        self.assertFalse(stance.path.any())

    def test_marginal_cost_rises(self):
        path = torch.tensor([0.009, 0.012, 0.015, 0.019, 0.021, 0.04])
        inc = ramp_increment(torch.full_like(path, 0.001), path)
        self.assertTrue((inc[1:5] > inc[:4]).all())
        torch.testing.assert_close(inc[-2:], torch.full((2,), 0.001))

    def test_paired_commands(self):
        dest = Path("results")
        files = (Path("model_1500.pt"), Path("teacher.pt"), dict(A=Path("bank"), B=Path("bank")))
        for mode in ("cpu", "gpu"):
            stages = PROFILE[mode][-2:]
            cmds = [make_command(Path("root"), dest, Path("assets"), files, mode, s) for s in stages]
            validate_pair(*cmds, dest)
            if mode == "gpu":
                self.assertEqual([s[2:] for s in stages], [[4096, 50, 25]] * 2)
            cmds[1][cmds[1].index("--seed") + 1] = "44"
            with self.assertRaises(AssertionError):
                validate_pair(*cmds, dest)
