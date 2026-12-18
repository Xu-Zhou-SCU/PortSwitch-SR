import unittest

import numpy as np

from portswitch_sr.physics import evaluate
from portswitch_sr.search import permute, transform
from portswitch_sr.vi_order import validate_vi, vi_atoms


class TestViOrder(unittest.TestCase):
    def setUp(self):
        self.names = [k+s for k in ('vce1', 'ice1', 'vce2', 'ice2', 'io')
                      for s in ('_prev', '_prev2')]
        self.orders = [[2, 1]]

    def test_validation(self):
        for args in (('exchange', 'off', self.orders), ('bad', 'compact', self.orders),
                     ('temporal', 'compact', [])):
            with self.assertRaises(ValueError):
                validate_vi(*args)
        self.assertEqual(list(vi_atoms(self.names, [], 'off')), [])
        self.assertEqual(list(vi_atoms(['io_prev'], self.orders, 'exchange')), [])

    def test_ties_and_directions(self):
        atoms = list(vi_atoms(self.names, self.orders, 'exchange'))
        self.assertEqual(len(atoms), 10)
        env = {k: np.ones(6) for k in self.names}
        env['ice1_prev2'] = np.array([1., np.nextafter(1., 2.), 2., .1, 0., -2.])
        np.testing.assert_array_equal(evaluate(atoms[0], env), [0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(evaluate(atoms[1], env), [0, 0, 0, 1, 1, 1])

    def test_exchange_and_reverse_both_lags(self):
        rng = np.random.default_rng(42)
        env = {k: rng.normal(size=100) for k in self.names}
        atoms = list(vi_atoms(self.names, self.orders, 'exchange'))
        spec = dict(reverse=['io'], channels=[2, 1])
        mapping, _ = permute(self.names, spec, 2)
        for j, other in enumerate([4, 5, 7, 6, 0, 1, 3, 2, 9, 8]):
            np.testing.assert_array_equal(evaluate(transform(atoms[j], mapping), env),
                                          evaluate(atoms[other], env))
