import unittest
import numpy as np
from v10_plan import landing, windows, select, OPTIONS


class TestLanding(unittest.TestCase):
    def test_sequence(self):
        from v10_sequence import keep_prefix, choose

        base = dict(
            path=[0],
            successes=0,
            merit=90.0,
            all_cm=72.0,
            short_cm=21.0,
            self_samples=10,
            end_cm=15.0,
            root_cm=22.0,
            rms_cm=41.0,
            peak_cm=3.0,
            peak50_cm=5.0,
            entry_cm=2.5,
        )
        high = dict(base, path=[1], successes=1, merit=3.0, peak_cm=4.0)
        clean = dict(base, path=[2], successes=1, merit=5.0, peak_cm=2.8)
        rows = [base, high, clean, dict(base, path=[3], merit=1.0)]
        self.assertEqual(keep_prefix(rows, 3), [0, 1, 3])
        self.assertEqual(choose(rows), (2, [0, 2, 3]))
        self.assertEqual(choose(rows[:2]), (0, [0]))

    def test_window(self):
        task = dict(start=166, begin=151, stop=176, end=195)
        self.assertEqual(windows([task], 0, 201)[151][1], 201)
        self.assertEqual(windows([task], 146, 200)[151][1], 200)
        early = dict(start=12, begin=0, stop=19, end=34)
        self.assertEqual(windows([early], 0, 201)[1][1], 51)
        self.assertFalse(windows([early], 14, 201))

    def test_contact_entry(self):
        f = np.zeros((260, 2))
        f[:65, 0] = 21
        f[145:230, 0] = 20
        f[240:, 0] = 20
        v = (f >= 20) * 0.5
        metrics = landing(f, v, [False] * len(v), 0, 176)
        self.assertEqual(len(metrics["arrivals"]), 1)
        self.assertEqual(metrics["arrivals"][0]["ms"], 3812)
        self.assertAlmostEqual(metrics["entry_cm"], 2.0)
        self.assertAlmostEqual(metrics["short_cm"], 2.0)
        self.assertAlmostEqual(metrics["all_cm"], 17.0)

    def test_keep_control(self):
        self.assertEqual(OPTIONS[0], ("base", 0.0, False))
        row = dict(
            complete=True,
            cost=8.0,
            all_cm=8.0,
            peak_cm=3.0,
            peak50_cm=3.0,
            self_samples=8,
            entry_cm=2.0,
            consecutive=6,
            rms_cm=26.0,
        )
        for key, value in dict(
            complete=False,
            all_cm=9.0,
            peak_cm=4.0,
            peak50_cm=5.0,
            self_samples=9,
            entry_cm=2.5,
            consecutive=4,
            rms_cm=27.0,
        ).items():
            self.assertEqual(select([row, dict(row, cost=1.0, **{key: value})])[0], 0)
        self.assertEqual(select([row, dict(row, cost=1.0, consecutive=5)])[0], 1)
