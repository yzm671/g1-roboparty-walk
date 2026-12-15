import unittest
from unittest.mock import patch
import numpy as np
from v9_eval import Trace
from v12_timing import brake_weight, choose, transfer_stats, motion_bounds
from v12_plan import Planner
from v12_joint import choose_full
from v12_review import recheck
from v12_alignment import alignment, support_by_interval
from v9_eval import describe


class TestTiming(unittest.TestCase):
    def test_interval_contacts(self):
        rows = (
            [([0.0, 0.0], None)] * 10
            + [([20.0, 0.0], None)] * 6
            + [([0.0, 19.0], None)] * 2
            + [([0.0, 0.0], None)] * 2
        )
        r = support_by_interval(rows, [[1, 2]])[0]
        self.assertEqual([r["left_ms"], r["neither_ms"], r["zero_force_ms"]], [12, 8, 4])

    def test_phase_alignment(self):
        x = np.zeros((20, 2))
        x[7:12] = [0.1, -0.12]
        x[8, 1] = -0.15
        x[12] = [-0.1, -0.3]
        r = alignment(x, dict(start=5, end=16, k=12, x=0.2))
        self.assertEqual(r, dict(target=12, intervals=[[8, 12]], peak=9, offset_ms=-60))

    def test_recheck(self):
        ok = dict(complete=True, consecutive=5, cost=2.0)
        miss = dict(ok, consecutive=0, cost=0.1)
        self.assertEqual(recheck([ok, dict(ok, cost=0.2)]), 0)
        self.assertEqual(recheck([miss, ok]), 1)
        self.assertEqual(recheck([dict(complete=False), miss]), 1)

    def test_joint_selection(self):
        base = dict(
            path=[0, 0], counts=[18, 0], peak50_cm=4.0, peak_cm=3.0, all_cm=80.0, end_cm=11.0, cost=1.0
        )
        rows = [base, dict(base, counts=[8, 4], cost=0.5), dict(base, counts=[5, 5], cost=2.0, end_cm=15.0)]
        self.assertEqual(choose_full(rows), 2)
        rows.append(dict(base, counts=[8, 6], cost=4.0))
        self.assertEqual(choose_full(rows), 3)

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
