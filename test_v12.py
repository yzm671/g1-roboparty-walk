import unittest
from unittest.mock import patch
import numpy as np
from v9_eval import Trace
from v12_timing import brake_weight, choose, transfer_stats, motion_bounds
from v12_plan import Planner
from v9_eval import describe


class TestTiming(unittest.TestCase):
    @patch("v12_plan.Window")
    @patch("v12_plan.schedule")
    def test_describe_matches_original_frame(self, schedule, window):
        e = dict(start=30, end=37, k=33, begin=17, stop=34, swing=0, x=-0.1)
        ref = np.zeros((201, 3))
        ref[30:38, :2] = [-0.1, -0.12]
        schedule.return_value = (ref, [e])
        p = Planner(None, None, {}, [e], 10)
        p.actual = ref[11:201, :2].tolist()
        p.tap.rows = [([0.0, 30.0], [0.0, 0.0])] * 1900
        p.tap.touch = [False] * 1900
        r = describe(e, p, p.tap, 10, [])
        self.assertEqual(r["rms_cm"], 0)
        self.assertEqual(r["consecutive"], 8)

    def test_brake(self):
        self.assertEqual(brake_weight(0.015, 0.5, False, True), 0.0)
        self.assertEqual(brake_weight(0.06, -0.4, False, True), 0.0)
        self.assertEqual(brake_weight(0.03, -0.5, False, False), 0.0)
        self.assertAlmostEqual(brake_weight(0.03, -0.5, False, True), 0.4)
        self.assertEqual(brake_weight(0.0, 0.0, True, False), 1.0)

    def test_bounds(self):
        self.assertEqual(motion_bounds(np.array([0, 1, 2, 1, 0.9, 0]), dict(begin=1, stop=5)), (2, 4))

    def test_short_slip(self):
        t = Trace()
        t.rows = (
            [([70.0, 20.0], [0.0, 0.5])] * 4
            + [([50.0, 0.0], [0.0, 0.0])] * 2
            + [([60.0, 20.0], [0.0, 1.0])] * 4
        )
        row = transfer_stats(t, 66, dict(begin=66, k=67, swing=1))
        self.assertEqual(row["first_speed"], 1.0)
        self.assertEqual(row["arrivals"][0]["ms"], 1334)
        self.assertEqual(row["loaded_ms"], 16)
        self.assertEqual(row["support_ms"], 20)
        self.assertAlmostEqual(row["double_cm"], 1.2)

    def test_no_contact(self):
        t = Trace()
        t.rows = [([0.0, 70.0], [0.0, 0.0])] * 10
        self.assertIsNone(transfer_stats(t, 0, dict(begin=0, k=1, swing=0))["first_speed"])

    def test_preserve_crossing(self):
        def x(n, c):
            return dict(complete=True, consecutive=n, cost=c)

        self.assertEqual(choose([x(6, 8), x(1, 0), x(5, 6), dict(complete=False)]), 2)
        self.assertEqual(choose([dict(complete=False), x(3, 9)]), 1)
