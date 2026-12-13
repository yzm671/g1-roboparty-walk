"""Test the offline stance audit independently of simulator installs."""

import unittest
import numpy as np

from contact_metrics import stances, high_resolution, agreement


class TestContactMetrics(unittest.TestCase):
    def test_load_on_both_sides_and_reset(self):
        f = np.zeros((11, 2))
        f[:, 0] = 20.0
        f[5, 0] = 19.99
        f[:4, 1] = 250.0
        f[6:, 1] = 200.0
        v = np.ones_like(f) * 0.2
        rows, mask, distance = stances(f, v)
        self.assertEqual(len(rows), 3)
        self.assertEqual(mask.sum(), 15)
        self.assertEqual(distance[6].sum(), 0.0)
        for r in rows:
            self.assertEqual(r["last"] - r["first"], 4)
            self.assertAlmostEqual(r["cm"], 1.6)
        self.assertAlmostEqual(distance[-1].sum(), 3.2)

    def test_substeps_and_gaps(self):
        f = np.zeros((2010, 2))
        f[9:50, 0] = 20.0
        f[9:49, 1] = 20.0
        v = np.where(f >= 20.0, 0.3, 0.0)
        high = dict(force=f, speed=v)
        h = high_resolution(high)
        self.assertEqual(h["count"], 1)
        self.assertAlmostEqual(h["peak_cm"], 2.4)
        self.assertAlmostEqual(h["worst"]["entry40_cm"], 1.2)
        self.assertAlmostEqual(h["worst"]["mid_cm"], 0.0)
        f[30, 0] = 0.0
        v[30, 0] = 0.0
        self.assertEqual(high_resolution(high)["count"], 0)
        rows, _, _ = stances(f[9::10], v[9::10], high=high)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["dense_gaps"], 1)
        self.assertAlmostEqual(rows[0]["dense_cm"], 2.34)
        self.assertAlmostEqual(rows[0]["cm"], 2.4)

    def test_paired_statistics(self):
        x = np.arange(6)
        stats = agreement(x < 3, x % 2 == 0)
        self.assertEqual(stats["both"], 2)
        self.assertEqual(stats["only_newton"], 1)
        self.assertEqual(stats["only_mj"], 1)
        self.assertEqual(stats["same"], 4)
        self.assertAlmostEqual(stats["iou"], 0.5)


if __name__ == "__main__":
    unittest.main()
