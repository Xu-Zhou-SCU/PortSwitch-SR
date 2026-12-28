"""Current-path diagnostics must not equate a gate command with conduction."""
import unittest

import numpy as np

from examples.path_support import _counts


class PathSupportTests(unittest.TestCase):
    def test_all_off_pair_and_other_paths(self):
        flip = np.array([1, 0, 3, 2])
        gate = np.array([[1, 1, 0, 0]]*3+[[0, 0, 0, 0], [1, 0, 0, 0]])
        prior = gate.copy()
        prior[0] = 0
        truth = np.array([[0, 0, 0, 0], [1, 2, 0, 0], [0, 0, 2, 0],
                          [0, 0, 0, 0], [0, 0, 0, 0]])
        prediction = np.array([[2, 1, 0, 0], [0, 1, 0, 0], [0, 0, 2, 0],
                               [1, 0, 0, 0], [1, 0, 0, 0]])
        a = _counts(gate, prior, flip, truth, prediction)
        self.assertEqual(a, dict(rows=5, fixed_rows=3, changed=1, held=2,
                                 all_off=1, all_off_false_on=1, paired=1,
                                 other_path=1, paired_false_on=1, paired_false_off=1,
                                 unequal_reflected_paths=1, fixed_x=3, fixed_s=4,
                                 fixed_fp=2, fixed_fn=1, changed_x=2, held_x=1,
                                 total_x=5, total_s=6))
        b = _counts(gate[:, flip], prior[:, flip], flip, truth[:, flip],
                    prediction[:, flip])
        self.assertEqual(a, b)

    def test_ignore_unpaired_channel_and_reject_bad_permutations(self):
        x = np.ones((3, 3))
        x[:, :2] = 0
        a = _counts(x, x, [1, 0, 2], x, x)
        self.assertEqual(a['fixed_rows'], 0)
        for invalid in ([1, 2, 0], [0, 0, 2], [-1, 0, 1], [0.0, 1.0, 2.0], [0, 1]):
            with self.assertRaises(ValueError):
                _counts(x, x, invalid, x, x)
