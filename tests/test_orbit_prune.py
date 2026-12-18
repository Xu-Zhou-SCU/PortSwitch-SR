"""Empirical implication on signed permutations is a training option only."""
import unittest

import numpy as np

from portswitch_sr.orbit_prune import prune
from portswitch_sr.physics import Trace, predict
from portswitch_sr.sweep import _validate_config


class TestOrbitPrune(unittest.TestCase):
    def setUp(self):
        self.names = ['ice1_prev', 'ice2_prev', 'io_prev', 'io_prev2']
        self.model = dict(inputs=self.names, channels=['S1', 'S2'],
                          rules=[['and', ['pos', self.names[0]], ['pos', self.names[1]]], 0])
        self.spec = [dict(channels=[2, 1], reverse=['io'])]
        self.rows = np.array([[1., 1., 2., 1.], [-1., -1., -1., -2.]])

    def trace(self):
        return Trace(self.rows, self.names, np.zeros((2, 2)), ['S1', 'S2'], np.array([0, 0]))

    def test_shorten_only_empirically(self):
        trial, stats = prune(self.model, self.trace(), self.spec, 'orbit')
        self.assertLess(stats['after'], stats['before'])
        np.testing.assert_array_equal(predict(self.model, self.rows), predict(trial, self.rows))
        unseen = np.array([[1., -1., 1., 1.]])
        self.assertFalse(np.array_equal(predict(trial, unseen), predict(self.model, unseen)))

    def test_opposite_role_vetoes_a_match(self):
        self.rows[0, 1] = -1.
        trial, report = prune(self.model, self.trace(), self.spec, 'orbit')
        self.assertIs(trial, self.model)
        self.assertEqual(report['matched'], 0)

    def test_protect_half_precision_boundary(self):
        self.rows[0, 1] = 1e-11
        self.assertIsNot(prune(self.model, self.trace(), self.spec, 'orbit')[0], self.model)
        self.assertIs(prune(self.model, self.trace(), self.spec, 'shield')[0], self.model)
        self.rows[0, 1] = 1e9
        self.assertIn('abstained', prune(self.model, self.trace(), self.spec, 'shield')[1])

    def test_validation(self):
        for mode in ('orbit', 'shield', 'typo'):
            with self.assertRaises(ValueError):
                _validate_config(self.trace(), dict(prune_roles=mode))
        self.assertIs(prune(self.model, self.trace(), [], 'off')[0], self.model)

    def test_never_modify_a_denominator(self):
        self.model['rules'][0] = ['pos', ['inv', ['add', 1., self.model['rules'][0]]]]
        self.assertIs(prune(self.model, self.trace(), self.spec, 'orbit')[0], self.model)
