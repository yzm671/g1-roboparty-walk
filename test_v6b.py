import unittest
from pathlib import Path

import torch

from touchdown import ANKLES, EntryStats, entry_increment, paired
from stance import StanceDistance
from v5 import support_cost
from v6b_run import PROFILE, make_command, validate_pair


class TestEntry(unittest.TestCase):
    def setUp(self):
        self.h = StanceDistance(2, "cpu")
        self.stats = EntryStats(2, "cpu", ANKLES)

    def tick(self, force=100.0, speed=0.1):
        f = torch.full((2, 2), float(force))
        v = torch.full_like(f, float(speed))
        extra = self.stats.step(self.h, f, v, torch.zeros(2, 4))
        dist = self.h.step(f, v)
        base, _ = support_cost(dist, self.h.path)
        torch.testing.assert_close(paired(base, extra, "entry_A"), base, atol=0, rtol=0)
        torch.testing.assert_close(paired(base, extra, "entry_B"), base + extra.sum(-1))
        return extra, base

    def test_time_and_charge(self):
        for i, expected in enumerate([0.0, 0.25, 0.25, 0.0, 0.0, 0.0], 1):
            extra, base = self.tick()
            torch.testing.assert_close(extra, torch.full_like(extra, expected))
            if i < 5:
                self.assertEqual(float(base.sum()), 0)
        row = self.stats.summary()
        self.assertAlmostEqual(row["total"], 2.0)
        self.assertAlmostEqual(row["qualified_total"], 2.0)
        self.assertEqual(row["long_samples"], 24)
        self.assertAlmostEqual(row["impulse_Ns"], 48.0)

    def test_reset_and_unload(self):
        self.tick()
        self.tick()
        self.stats.reset([0])
        self.h.reset([0])
        extra, _ = self.tick()
        torch.testing.assert_close(extra, torch.tensor([[0.0, 0.0], [0.25, 0.25]]))
        self.assertEqual(self.tick(19.99)[0].sum(), 0.0)
        self.assertEqual(self.tick(20.0)[0].sum(), 0.0)
        self.assertGreater(float(self.tick(20.0)[0].sum()), 0.0)
        self.assertEqual(self.stats.summary()["qualified_total"], 0.0)

    def test_saturation_load_weight_and_no_velocity(self):
        f = torch.tensor([19.999, 20.0, 50.0, 100.0, 300.0, 1e7, 1e7])
        prev = torch.tensor([900.0, 20.0, 50.0, 100.0, 300.0, 100.0, 1e7])
        v = torch.full_like(f, 1.0e5)
        n = torch.ones_like(f, dtype=torch.long)
        r = entry_increment(prev, f, v, v, n)
        self.assertTrue(torch.isfinite(r).all() and (r < 1).all())
        self.assertTrue((r[1:5] > r[:4]).all())
        self.assertEqual(r[0], 0)
        self.assertEqual(r[3], r[5])
        self.assertEqual(entry_increment(prev, f, v * 0, v * 0, n).sum(), 0)

    def test_pair_contract(self):
        dest = Path("out")
        files = (Path("model_1550.pt"), Path("policy.pt"), dict(A=Path("bank"), B=Path("bank")))
        for mode in ("cpu", "gpu"):
            cmd = [
                make_command(Path("root"), dest, Path("assets"), files, mode, s) for s in PROFILE[mode][-2:]
            ]
            validate_pair(*cmd, dest)
            cmd[1][cmd[1].index("--resume-after") + 1] = "1500"
            with self.assertRaises(AssertionError):
                validate_pair(*cmd, dest)

    def test_pause_conditions(self):
        from tempfile import TemporaryDirectory
        import json
        from v6b_guard import reason

        good = dict(
            short_or_pending_fraction=0.05,
            mean_support_ms=200,
            ankle_outside=10,
            foot_samples=1000,
            invalid=0,
        )
        row = dict(iteration=1575, entry=good, turns={"complete": 3})
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "A/reviews").mkdir(parents=True)
            (folder / "A/reviews/state.json").write_text(json.dumps({"history": [row]}))
            dev = {"dev": {"success": True}}
            self.assertIsNone(reason(row, dev, "B", folder / "B"))
            for change in [
                dict(mean_support_ms=100),
                dict(short_or_pending_fraction=0.3),
                dict(ankle_outside=30),
                dict(invalid=1),
            ]:
                self.assertIsNotNone(reason(dict(row, entry=dict(good, **change)), dev, "B", folder / "B"))
            self.assertIsNotNone(reason(row, {"original": {"success": False}}, "A", folder / "A"))


if __name__ == "__main__":
    unittest.main()
