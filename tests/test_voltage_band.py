import unittest

import numpy as np

from examples.voltage_band import count_limits, summarize


class VoltageBandTest(unittest.TestCase):
    def test_endpoints_and_reflection(self):
        u = np.array([2., -2., 2., -2., 2.])
        r = np.ones(5)
        translated = u+np.array([.5, -.5, .25, -.25, 0.])
        new_r = np.array([1.5, .5, 1., .75, 1.])
        expected = dict(rows=5, moved=4, expanded=2, doubled=1, pinned=2, narrowed=2)
        self.assertEqual(count_limits(u, r, translated, new_r), expected)
        self.assertEqual(count_limits(-u, r, -translated, new_r), expected)

    def test_change_only_in_radius(self):
        a = count_limits([0., 1.], [1., 1.], [0., 1.], [1.25, .5])
        self.assertEqual(a, dict(rows=2, moved=0, expanded=1, doubled=0, pinned=0, narrowed=1))

    def test_invalid_input(self):
        for r in ([-.5], [np.nan], [np.inf], [], [[0.]], [.25, .25]):
            with self.assertRaises(ValueError):
                count_limits([1.], [.5], [1.], r)
        with self.assertRaises(ValueError):
            summarize({'resolution': 'orbit_ratio'}, np.empty((1, 0)))
