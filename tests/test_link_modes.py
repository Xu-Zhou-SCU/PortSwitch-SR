import unittest

import numpy as np

from portswitch_sr.link_modes import link_atoms, validate_link
from portswitch_sr.physics import evaluate
from portswitch_sr.role_pool import pool_roles
from portswitch_sr.search import permute, transform


class LinkTests(unittest.TestCase):
    def setUp(self):
        self.names = [a + lag for lag in ('_prev', '_prev2')
                      for a in ('vce1', 'vce2', 'Udcp1', 'Udcn1')] + ['vfvd']
        self.rails = ['Udcp1_prev', 'Udcn1_prev']
        self.spec = dict(channels=[2, 1], ports={'Udcp1': 'Udcn1', 'Udcn1': 'Udcp1'})

    def test_signed_exchange_and_delays(self):
        mapping, order = permute(self.names, self.spec, 2)
        rng = np.random.default_rng(42)
        env = {k: rng.normal(size=128) for k in self.names}
        atoms = list(link_atoms(self.names, [order], self.rails, 'advance'))
        self.assertEqual(len(atoms), 16)
        for i in range(16):
            swapped = transform(atoms[i], mapping)
            expected = i if i % 8 < 4 else i ^ 1
            np.testing.assert_array_equal(evaluate(swapped, env), evaluate(atoms[expected], env))
            self.assertEqual(transform(swapped, mapping), atoms[i])

    def test_zero_cancellation_and_guard(self):
        values = {k: np.ones(5) for k in self.names}
        values['vfvd'][:] = 0.
        values['vce1_prev'] = np.array([1., np.nextafter(1., 2.), .25, 2., 1.])
        values['vfvd'][-1] = .5
        cols = list(link_atoms(self.names, [[2, 1]], self.rails, 'link'))
        for i, expected in enumerate([[0, 0, 0, 1, 0], [0, 0, 1, 0, 0]]):
            np.testing.assert_array_equal(evaluate(cols[i], values), expected)

    def test_total_link_and_missing_inputs(self):
        names = ['vce1_prev', 'vce2_prev', 'udc_prev']
        self.assertEqual(len(list(link_atoms(names, [[2, 1]], None, 'advance'))), 6)
        self.assertEqual(list(link_atoms(names, [[2, 3, 1]], None, 'link')), [])
        self.assertEqual(list(link_atoms(self.names, [[2, 1]], None, 'link')), [])
        self.assertEqual(list(link_atoms(self.names, [], None, 'off')), [])
        for args in [('invalid', 'compact', [1]), ('link', 'off', [1]), ('link', 'compact', [])]:
            with self.assertRaises(ValueError):
                validate_link(*args)

    def test_protect_transferred_roles(self):
        # The shorter feature fits one role but damages a correct partner row.
        jobs = {(j, 'on'): (3, 12, 1, {}) for j in (0, 1)}
        bits = {'long': 1, 'long2': 1, 'pick': 1, 'pick2': 3}
        transfer = [({'long': 'long2', 'pick': 'pick2'}, [2, 1])]
        select = pool_roles(jobs, transfer, bits.get, 4, 'compact',
                            0, 1, 8, [(1, 'pick')], shield=True)
        original = dict(expr='long', nodes=1)
        result, record = select(0, original)
        self.assertIs(result, original)
        self.assertGreater(record['rejected'], 0)
