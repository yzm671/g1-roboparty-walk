import unittest

from v8_run import probe_gate
from v8_review import compare_crossing


class ReviewTest(unittest.TestCase):
    def test_gate(self):
        rows = {f"dev_{i:02d}": dict(success=True) for i in range(4)}
        rows["original"] = {"success": True, "pass": True, "max_slip_cm": 2.0}
        probe = dict(results=rows, limits={"max_slip_cm": 2.0})
        self.assertIsNone(probe_gate(probe))
        rows["original"].update({"pass": False, "max_slip_cm": 2.65})
        self.assertEqual(probe_gate(probe)["exceeded"], {"max_slip_cm": 2.65})
        rows["dev_01"]["success"] = False
        self.assertEqual(probe_gate(probe)["clips"], ["dev_01"])

    def test_no_score_for_early_stop(self):
        row = dict(metrics=dict(success=False), reference_sha="same")
        r = dict(sustained=0, complete=13, terminated=0)
        score = dict(dev_00=row, dev_02=row, restart={k: r for k in ("100", "200", "400")})
        check = compare_crossing(score, score)
        self.assertFalse(check["dev_00_complete"])
        self.assertFalse(check["sustained_400"])
