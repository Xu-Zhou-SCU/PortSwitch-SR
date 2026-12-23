import unittest

import numpy as np

from examples.held_crossings import audit
from portswitch_sr.physics import Trace


class HeldCrossingTests(unittest.TestCase):
    def trace(self, actual=0.9):
        # At row 1 the gate has held for a single interval. At row 3
        # a fresh extrapolation would need the next trajectory to score.
        a = [[1, 0, 10., 10.], [1, 1, 1., 10.],
             [1, 1, actual, 1.], [1, 1, actual/4, actual]]
        return Trace(np.tile(a, (2, 1)), ['G1', 'G1_prev', 'io2_prev', 'io2_prev2'],
                     np.zeros((8, 1), dtype=np.int8), ['S1'], np.repeat([1, 2], 4),
                     np.tile(np.arange(4)*1.e-5, 2))

    def test_extrapolation_and_group_boundary(self):
        t = self.trace()
        results = audit(t, 1e-6)
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertEqual(r['port'], 'io2')
            self.assertEqual(r['events'], 2)
            self.assertEqual(r['missing_context'], 1)
            self.assertEqual(r['opposite_after_change'], 1)
            self.assertEqual(r['opposite_after_hold'], 0)
        t.X[0, 1] = 1
        self.assertEqual(audit(t, 1e-6)[0]['opposite_after_hold'], 1)

    def test_missing_and_correct_signs(self):
        self.assertEqual(audit(self.trace(0.), 1e-6)[0]['weak'], 1)
        self.assertEqual(audit(self.trace(-1.), 1e-6)[0]['correct'], 1)

    def test_misaligned_or_invalid(self):
        for eps in [-1., float('inf'), float('nan')]:
            with self.assertRaises(ValueError):
                audit(self.trace(), eps)
        for index in [1, 3]:
            t = self.trace()
            t.X[2, index] = 0
            with self.assertRaises(ValueError):
                audit(t, 1e-6)
        t = self.trace()
        t.time[1] = t.time[0]
        with self.assertRaises(ValueError):
            audit(t, 1e-6)
