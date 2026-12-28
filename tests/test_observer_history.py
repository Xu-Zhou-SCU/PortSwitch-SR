"""Sensitivity analysis uses paired device events, never marginal subtraction."""
import unittest

import numpy as np

from examples.observer_history import _counts, source


class HistoryTest(unittest.TestCase):
    def test_events_and_overlapping_components(self):
        # The first four errors appear under pressure. An old error is
        # repaired and another persists. The individual counts may overlap.
        y = np.zeros((7, 16, 1), dtype=np.int8)
        y[[0, 1, 2, 3, 5], 15, 0] = 1
        y[[4, 5], 0, 0] = 2
        y[[0, 2, 6], 1, 0] = 1
        y[[1, 2, 4], 14, 0] = 2
        y[1, [2, 4, 6], 0] = 1
        truth = np.zeros((7, 1), dtype=np.int8)
        result = _counts(y, truth)
        self.assertEqual(result, dict(
            nominal=2, sample_only=3, history_only=3, disturbed=5,
            fixed=1, added=4, sample_exclusive=1, history_exclusive=1,
            either=1, joint=1, past_g=1, past_current=1,
            past_g_and_current=1, past_other=0))
        inverse = _counts((y == 0).astype(np.int8), 1-truth)
        self.assertEqual(result, inverse)

    def test_state_change_while_conducting_is_not_an_x_error(self):
        y = np.full((5, 16, 2), 2, dtype=np.int8)
        truth = np.ones((5, 2), dtype=np.int8)
        self.assertFalse(any(_counts(y, truth).values()))
        with self.assertRaises(ValueError):
            _counts(y[:, :-1], truth)
        with self.assertRaises(ValueError):
            source({'schema': 'port-law-v3'})
