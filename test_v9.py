import unittest
import numpy as np
from v9_support import classify, clip_norm, basis, schedule, can_guide
from v9_eval import contact_stats, summarize


class SupportTest(unittest.TestCase):
    def test_prediction_cost(self):
        from v9_predict import rank

        zeros = np.zeros(2)
        loaded = np.zeros((10, 2), dtype=bool)

        def score(slip):
            return rank(zeros, zeros, zeros, zeros, loaded, np.array(slip), 1, np.zeros(29))

        self.assertEqual(score([0.0, 0.0]), 0)
        self.assertGreater(score([0.003, 0.0]), score([0.0, 0.003]))
        loaded[4, 1] = True
        self.assertAlmostEqual(score([0.0, 0.0]), 0.1)

    def test_load_gating(self):
        self.assertFalse(can_guide([20, 300], 0))
        self.assertFalse(can_guide([0, 0], 1))
        self.assertTrue(can_guide([20, 19], 1))
        speed = np.tile([0.36, 3.63], (201, 1))
        self.assertEqual(classify(dict(x=-0.36, start=30), speed)["swing"], 1)

    def test_role(self):
        speed = np.tile([0.03, 2.0], (201, 1))
        left_front = dict(x=0.4, start=30)
        role = classify(left_front, speed)
        self.assertTrue(role["behind"])
        self.assertEqual(role["swing"], 1)
        self.assertFalse(classify(left_front, speed[:, ::-1])["behind"])
        self.assertTrue(classify(dict(x=-0.4, start=30), speed[:, ::-1])["behind"])
        self.assertIsNone(classify(left_front, np.ones_like(speed)))
        self.assertIsNone(classify(left_front, np.zeros_like(speed)))

    def test_interval(self):
        data = dict(
            body_names=np.array(["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"]),
            body_pos_w=np.zeros((201, 3, 3)),
            body_quat_w=np.tile([0.0, 0.0, 0.0, 1.0], (201, 3, 1)),
            body_lin_vel_w=np.zeros((201, 3, 3)),
        )
        data["body_pos_w"][:, 1, 0] = 0.38
        data["body_pos_w"][30:54, 1, 1] = -0.15
        data["body_pos_w"][39, 1, 1] = -0.22
        data["body_lin_vel_w"][12:36, 2, 0] = 2.0
        ref, events = schedule(data)
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]["begin"], events[0]["stop"]), (15, 36))
        self.assertEqual(ref[39, 1], -0.22)

    def test_norm(self):
        v = clip_norm(np.array([3.0, 4.0]), 2.5)
        np.testing.assert_allclose(v, [1.5, 2.0])
        np.testing.assert_allclose(basis(np.pi / 2) @ np.array([1, 0, 0]), [0, 1, 0], atol=1.0e-8)

    def test_short_and_long(self):
        f = np.full((41, 2), 20.0)
        f[0, 1] = 0
        v = (f >= 20).astype(float)
        r = contact_stats(f, v, [False] * len(f), 1)
        self.assertAlmostEqual(r["all_cm"], 16.2)
        self.assertAlmostEqual(r["short_cm"], 8.0)
        self.assertAlmostEqual(r["stance_side_cm"], 8.2)
        self.assertAlmostEqual(r["peak_cm"], 8.0)
        self.assertEqual(summarize([dict(valid=False, consecutive=8)])["sustained"], 0)
