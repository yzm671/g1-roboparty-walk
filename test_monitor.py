import unittest
from monitor import decision, score


class SelectionTest(unittest.TestCase):
    def test_review(self):
        history = [
            dict(iteration=100 * (i + 1), score=value, all_pass=False)
            for i, value in enumerate([0.1, 0.2, 0.29, 0.3, 0.299, 0.3, 0.308, 0.309])
        ]
        self.assertIsNone(decision(history[:-1]))
        self.assertEqual(decision(history), "dev_plateau")
        history[-1]["score"] = 0.35
        self.assertIsNone(decision(history))
        history[-1]["all_pass"] = True
        self.assertIsNone(decision(history))
        history[-2]["all_pass"] = True
        self.assertEqual(decision(history), "accepted_dev_twice")

    def test_collapse(self):
        bad = [
            dict(iteration=100 * (i + 1), score=0.08, all_pass=False, original_pass=False, completed_dev=0)
            for i in range(4)
        ]
        self.assertIsNone(decision(bad[:-1]))
        self.assertEqual(decision(bad), "dev_collapse")

    def test_missing_metrics(self):
        early = dict(success=False, steps=201)
        weak = {"success": True, "mean_cm": 20, "endpoint_cm": 40, "max_slip_cm": None, "pass": False}
        self.assertLess(score(early), score(weak))
        self.assertLess(score(weak), score({**weak, "max_slip_cm": 1.2}))

    def test_extension_budget_and_early_stops(self):
        h = [
            dict(iteration=i, score=0.63, completed_dev=4, original_pass=True, all_pass=False)
            for i in (1200, 1300, 1400, 1500, 1600)
        ]
        for n in range(1, 5):
            self.assertIsNone(decision(h[:n]))
        self.assertEqual(decision(h), "dev_plateau")
        h[-1]["score"] = 0.69
        self.assertIsNone(decision(h))
        self.assertEqual(decision([dict(x, all_pass=True) for x in h[:2]]), "accepted_dev_twice")
        self.assertEqual(
            decision([dict(x, completed_dev=0, original_pass=False) for x in h[:3]]), "dev_collapse"
        )
