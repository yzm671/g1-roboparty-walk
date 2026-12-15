import unittest

import numpy as np
from v7_event import local_spacing, crossings, compare_steps
from v7_crossing import foot_budget, measure, pack


class EventTest(unittest.TestCase):
    def test_relative_coordinates_and_yaw(self):
        # Same left-ahead, crossed pose, rotated by 90 degrees and translated.
        left = np.array([[0.4, -0.2, 0], [3.2, 4.4, 0.1]])
        right = np.array([[0, 0, 0], [3, 4, 0.1]])
        np.testing.assert_allclose(
            local_spacing(left, right, np.array([0, np.pi / 2])), [[0.4, -0.2], [0.4, -0.2]]
        )

    def test_correct_lead_and_time_alignment(self):
        ref = np.array([[0.3, 0.1], [0.3, 0.05], [0.3, -0.2], [0.3, -0.1], [0.3, 0.2]])
        (event,) = crossings(ref)
        self.assertEqual((event["start"], event["end"]), (2, 3))
        result = measure(event, ref[1:], 0)
        self.assertTrue(result["order"] and result["deep"])
        self.assertEqual(result["consecutive"], 2)
        wrong = ref[1:] * [-1, 1]
        self.assertFalse(measure(event, wrong, 0)["order"])
        self.assertFalse(compare_steps(ref, wrong)["episodes"][0]["correct_order_pad100"])
        self.assertFalse(measure(event, ref[1:3], 0)["complete"])

    def test_frame_padding_never_wraps(self):
        data = dict(x=np.arange(201), names=np.array(["left", "right"]), fps=np.array([50]))
        with np.load(pack(data, 161)) as z:
            np.testing.assert_array_equal(z["x"][:40], np.arange(161, 201))
            self.assertTrue((z["x"][40:] == 200).all())
            np.testing.assert_array_equal(z["names"], data["names"])

    def test_80ms_qualification_and_accounting(self):
        f = np.zeros((2010, 2))
        # A 41-point contact straddles the window boundary. Keep its global classification.
        f[1740:1781, 0] = 20
        f[1750:1790, 1] = 20
        f[1900:2000, 1] = 19
        q = foot_budget(f, (f >= 20).astype(float))
        self.assertAlmostEqual(q["L"]["long_cm"], 6.2)
        self.assertAlmostEqual(q["R"]["short_cm"], 8.0)
        for foot in q.values():
            self.assertAlmostEqual(foot["all_cm"], foot["short_cm"] + foot["long_cm"])
