import unittest
import numpy as np
from v14_windows import turns


class Coverage(unittest.TestCase):
    def test_contiguous_turns(self):
        p = np.zeros((201, 2))
        p[:, 0] = np.cumsum(np.repeat([1.0, -1.0, 1.0], [50, 75, 76])) / 50
        self.assertEqual(len(turns(p)), 2)
        self.assertEqual(len(turns(p[:100])), 1)
        self.assertEqual(turns(0.15 * p), [])
        self.assertEqual(turns(np.zeros_like(p)), [])

    def test_reflected_pose_and_midpoint(self):
        from v14_repair import reflect, samples

        q = np.arange(22, dtype=float).reshape(2, 11)
        q[:, 3:7] = [[1, 0, 0, 0], [-1, 0, 0, 0]]
        names = ["left_hip_roll", "right_hip_roll", "left_elbow", "right_elbow"]
        y = reflect(q, names)
        np.testing.assert_array_equal(y[:, 7], -q[:, 8])
        np.testing.assert_array_equal(y[:, 9], q[:, 10])
        np.testing.assert_array_equal(reflect(y, names), q)
        np.testing.assert_array_equal(samples(q)[1, 3:7], [1, 0, 0, 0])
        dense = samples(q, 10)
        self.assertEqual(dense.shape, (11, 11))
        np.testing.assert_array_equal(dense[::5], samples(q))

    def test_switch_requires_support(self):
        from v14_bank import transfers

        xyz = np.zeros((31, 2, 4, 3))
        xyz[:11, 1, :, 2] = 0.02
        xyz[18:, 0, :, 2] = 0.02
        self.assertEqual(transfers(xyz), [[17, 0, 1]])
        xyz[13:15, :, :, 2] = 0.02
        self.assertEqual(transfers(xyz), [])

    def test_original_and_turn_gates(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from v4_bank import write
        from v14_cpu import CPU, regression

        with TemporaryDirectory() as temp:
            dest = Path(temp)
            d = dest / CPU[0] / "reviews" / "1552"
            d.mkdir(parents=True)
            rows = {name: dict(success=True) for name in ("original", "dev_00", "dev_01", "dev_02", "dev_03")}
            rows["original"].update({"pass": True, "max_slip_cm": 1.87})
            walk = dict(results=rows, limits={"max_slip_cm": 2})
            write(d / "results.json", walk)
            write(d / "turns.json", dict(summary=dict(complete=3)))
            self.assertIsNone(regression(dest, CPU))
            rows["original"].update({"pass": False, "max_slip_cm": 2.44})
            write(d / "results.json", walk)
            self.assertEqual(regression(dest, CPU)["reason"], "original_walk_regression")
            write(d / "turns.json", dict(summary=dict(complete=2)))
            self.assertEqual(regression(dest, CPU)["reason"], "turn_termination")
