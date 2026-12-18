"""Synthetic roles, strict thresholds and carrier selection."""
import unittest

import numpy as np

from portswitch_sr.path_pairs import _involution, _splits, pair_paths, validate_paths
from portswitch_sr.physics import Trace, predict
from portswitch_sr.search import fit, pack, permute


class TestPathPairs(unittest.TestCase):
    def setUp(self):
        self.spec = dict(channels=[2, 1], reverse=['io'])
        x = np.tile([-3., -2., 2., 3.], 12)
        self.d = Trace(np.column_stack([np.ones((len(x), 2)), x]),
                       ['G1', 'G2', 'io_prev'],
                       np.column_stack([1+(x > 0), 1+(x < 0)]),
                       ['S1', 'S2'], np.zeros(len(x)))

    def test_mode(self):
        for mode, maps in [('other', [self.spec]), ('paired', [])]:
            with self.assertRaises(ValueError):
                validate_paths(mode, maps)
        validate_paths('off', [])

    def test_signed_inverse(self):
        d = self.d
        self.assertTrue(_involution(d.names, *permute(d.names, self.spec, 2)))
        self.assertFalse(_involution(['a', 'b'], {'a': ('mul', -1., 'b'), 'b': 'a'}, [2, 1]))
        self.assertFalse(_involution([], {}, [2, 3, 1]))

    def test_ties(self):
        self.assertEqual(list(_splits(np.zeros(4), np.array([1, 0, 1, 0]))), [])
        self.assertEqual(list(_splits(np.arange(4.), np.array([0, 0, 1, 1]))), [1.5, 0.5])

    def test_paired_fits_in_both_orientations(self):
        d = self.d
        mask = np.arange(len(d.X)) < 32
        keys = [(j, 'igbt') for j in (0, 1)]
        jobs = {k: (pack(mask), pack(~mask), pack(d.y[:, k[0]] == 2), {}) for k in keys}
        old = {k: ('and', ('pos', 'G1'), ('pos', 'G2')) for k in keys}
        for mode in ('individual', 'paired'):
            changes, records = pair_paths(d, jobs, old, [self.spec], mode, 3, 4, 12)
            self.assertEqual(set(changes), set(keys))
            self.assertEqual(records[0]['changed'], [True, True])
            result = predict(dict(inputs=d.names, channels=d.channels,
                                  rules=[changes[k] for k in keys]), d.X)
            np.testing.assert_array_equal(result, d.y-1)
            self.assertEqual(old[keys[0]][0], 'and')

    def test_one_class_abstains(self):
        full = pack(np.ones(len(self.d.X), bool))
        jobs = {(i, 'igbt'): (full, 0, full, {}) for i in range(2)}
        self.assertEqual(pair_paths(self.d, jobs, {}, [self.spec], 'paired', 3, 4, 8), ({}, []))

    def test_end_to_end(self):
        extra = ['io_prev2'] + [f'{role}{i}_prev{lag}' for role in ('ice', 'vce')
                                for i in (1, 2) for lag in ('', '2')]
        history = np.zeros((len(self.d.X), len(extra)))
        self.d = Trace(np.column_stack((self.d.X, history)), self.d.names + extra,
                       self.d.y, self.d.channels, self.d.group)
        kwargs = dict(iterations=0, steps=2, tune=False, symmetries=[self.spec])
        base, _ = fit(self.d, **kwargs)
        for mode in ('individual', 'paired'):
            model, audit = fit(self.d, path_pairs=mode, **kwargs)
            self.assertEqual(audit['path_pairs']['mode'], mode)
            np.testing.assert_array_equal(predict(model, self.d.X) != 0, predict(base, self.d.X) != 0)
