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
