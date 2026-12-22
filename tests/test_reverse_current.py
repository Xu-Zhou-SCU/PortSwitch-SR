from copy import deepcopy
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from examples.reverse_current import fit_reverse, reverse_model
from portswitch_sr.physics import predict


class ReverseCurrentTests(unittest.TestCase):
    def setUp(self):
        self.names = ['vfvd', 'G1', 'G2', 'G3', 'G4']
        self.names += [f'{key}{j}_prev' for key in ('ice', 'vce', 's') for j in range(1, 7)]
        self.specs = [dict(channels=[4, 3, 2, 1, 6, 5])]
        self.forward = dict(gain=1., limit=.5,
                            roles=[dict(target=4, plus=0, minus=1),
                                   dict(target=5, plus=3, minus=2)])
        self.x = np.zeros((12, len(self.names)))
        self.col('vfvd')[:] = .25
        bindings, rules = [], [0] * 6
        for p, j, n in ((1, 2, 5), (4, 3, 6)):
            self.col(f'G{j}')[:] = 1.
            self.col(f's{j}_prev')[:] = 1.
            self.col(f'vce{p}_prev')[:] = np.arange(len(self.x))
            self.col(f'vce{n}_prev')[:] = 1.
            self.col(f'ice{n}_prev')[:] = .625
            current = f'ice{j}_prev'
            self.col(current)[:] = self.col(f'vce{p}_prev') - .625
            key = 'recovered_' + current
            bindings.append([key, current])
            path = ['add', 1, ['and', ['pos', f'G{j}'], ['pos', key]]]
            rules[j-1] = ['mul', ['pos', key], path]
        self.model = dict(format='portswitch-sr/2', inputs=self.names, rules=rules, bindings=bindings,
                          channels=[f'S{j}' for j in range(1, 7)])

    def col(self, name):
        return self.x[:, self.names.index(name)]

    def fit(self):
        data = SimpleNamespace(X=self.x, names=self.names, channels=self.model['channels'])
        with patch('examples.reverse_current.fit_current', return_value=[self.forward]):
            return fit_reverse(data, self.specs)

    def test_inverted_roles_and_drop(self):
        reverse = self.fit()[0]['reverse']
        self.assertEqual(reverse['gain'], .5)
        self.assertEqual(reverse['scale'], 2)
        self.assertTrue(reverse['drop_observed'])
        self.assertEqual([r['target'] for r in reverse['roles']], [1, 2])
        self.col('ice5_prev')[3] += .01
        self.assertFalse(self.fit())

    def test_need_support_and_matching_permutation(self):
        self.col('s2_prev')[:] = 0
        self.assertFalse(self.fit())
        self.col('s2_prev')[:] = 1
        self.specs = [dict(channels=[1, 2, 3, 4, 6, 5])]
        self.assertFalse(self.fit())

    def test_bad_fit_state_and_balance(self):
        self.col('s5_prev')[0] = 2
        with self.assertRaises(ValueError):
            self.fit()
        self.col('s5_prev')[0] = 0
        self.col('ice3_prev')[0] += .01
        self.assertFalse(self.fit())

    def test_gate_matches_every_state_and_preserves_path(self):
        rules = self.fit()
        saved = deepcopy(self.model)
        trial = reverse_model(self.model, rules)
        self.assertEqual(saved, self.model)
        for j in (1, 2):
            self.assertEqual(saved['rules'][j][2], trial['rules'][j][2])
        states = list(product(range(3), range(3), range(2)))
        self.x = np.tile(self.x[0], (len(states), 1))
        for name, values in zip(('s2_prev', 's1_prev', 's5_prev'), zip(*states)):
            self.col(name)[:] = values
        self.col('ice2_prev')[:] = 1.
        y = predict(trial, self.x)
        np.testing.assert_array_equal(y[:, 1], [0 if s == (1, 0, 0) else 2 for s in states])
        self.assertEqual(int(np.sum(y[:, 2])), 0)

    def test_release_only_and_mirrored_voltage(self):
        rules = self.fit()
        trial = reverse_model(self.model, rules)
        protected = reverse_model(self.model, rules, release_only=True)
        for j in (2, 3):
            self.col(f'ice{j}_prev')[:] = -1.
        y = predict(trial, self.x)
        # A new turn-on keeps the old current-path decision.
        np.testing.assert_array_equal(y[:, 1], [0] + [1]*11)
        np.testing.assert_array_equal(y[:, 2], y[:, 1])
        self.assertFalse(predict(protected, self.x).any())

    def test_ungated_signed_zero_and_pair_veto(self):
        trial = reverse_model(self.model, self.fit())
        for p, j, n in ((1, 2, 5), (4, 3, 6)):
            self.col(f's{j}_prev')[:] = 0
            self.col(f's{n}_prev')[:] = 1
            self.col(f'vce{p}_prev')[:] = 0
            self.col(f'vce{j}_prev')[:] = 1
            self.col(f'ice{n}_prev')[:] = -0.
        self.col('ice6_prev')[0] = 0.
        np.testing.assert_array_equal(predict(trial, self.x)[:2, 4:], [[1, 0], [0, 0]])

    def test_missing_mirror_or_binding_is_rejected(self):
        rules = self.fit()
        rules[0]['reverse']['roles'].pop()
        with self.assertRaises(ValueError):
            reverse_model(self.model, rules)
        self.model['bindings'] = []
        with self.assertRaises(ValueError):
            reverse_model(self.model, self.fit())
