"""Co-commanded paths with opposite branch currents and a signed external port."""
import unittest

import numpy as np

from portswitch_sr.path_pairs import pair_paths
from portswitch_sr.physics import Trace, evaluate


class SharedPathTests(unittest.TestCase):
    def setUp(self):
        def values(a):
            return np.tile(a, 2).astype(float)

        gate = np.ones(16)
        held = values([1, 1, 1, 1, 0, 0, 0, 0])
        branch = values([1, -1, 1, -1, 1, -1, 1, -1])
        prior = values([1, -1, 2, -6, 1, -1, 1, -1])
        port = values([1, -1, -0., 1, -1, 1, 1, -1])
        voltage = values([1, 1, 1, 1, 4, -4, 1, -1])
        self.env = dict(G1=gate, G2=gate.copy(), G1_prev=held, G2_prev=held.copy(),
                        ice1_prev=branch, ice2_prev=-branch, ice1_prev2=prior, ice2_prev2=-prior,
                        vce1_prev=voltage, vce2_prev=np.zeros(16),
                        io_prev=port, io_prev2=-port, upper_prev=5*gate, lower_prev=3*gate)
        self.y = np.column_stack((1+(branch > 0), 1+(branch < 0))).astype(np.int8)
        self.spec = dict(channels=[2, 1], ports={'upper': 'lower', 'lower': 'upper'}, reverse=['io'])
        self.previous = {(0, 'igbt'): 0, (1, 'igbt'): 1}

    def proposals(self, mode='series_rails', depth=25):
        env = self.env
        d = Trace(np.column_stack(list(env.values())), list(env), self.y, ['S1', 'S2'], np.zeros(16))
        train = np.arange(16) < 8
        return pair_paths(d, {}, self.previous, [self.spec], mode, 6, 4, depth,
                          train=train, valid=~train, rails=['upper_prev', 'lower_prev'], support=2)

    def test_orient_and_limit(self):
        rules, audit = self.proposals()
        self.assertEqual(set(rules), set(self.previous))
        self.assertTrue(audit[0]['reverse'])
        self.assertEqual(audit[0]['edge'], 8)
        for key, expr in rules.items():
            np.testing.assert_array_equal(evaluate(expr, self.env), self.y[:, key[0]] == 2)
        self.assertEqual(self.proposals('series'), ({}, []))
        self.assertEqual(self.proposals(depth=2), ({}, []))

    def test_permutation_and_port_polarity(self):
        rules, _ = self.proposals()
        flip = {k: v.copy() for k, v in self.env.items()}
        for k in self.env:
            if '1' in k:
                other = k.replace('1', '2')
                flip[k], flip[other] = flip[other], flip[k]
        flip['upper_prev'], flip['lower_prev'] = flip['lower_prev'], flip['upper_prev']
        for p in ['io_prev', 'io_prev2']:
            flip[p] = -flip[p]
        forward, reverse = [rules[k] for k in self.previous]
        np.testing.assert_array_equal(evaluate(forward, flip), evaluate(reverse, self.env))
        self.env['io_prev'] *= -1
        self.env['io_prev2'] *= -1
        self.assertFalse(self.proposals()[1][0]['reverse'])

    def test_unseen_gate_uses_prior_expression(self):
        rules, _ = self.proposals()
        for (j, _), expr in rules.items():
            env = dict(self.env)
            env[f'G{2-j}'] = np.zeros(16)
            np.testing.assert_array_equal(evaluate(expr, env), np.full(16, j))

    def test_inconsistent_evidence_abstains(self):
        for k in ['G2', 'G2_prev', 'ice2_prev', 'ice2_prev2', 'upper_prev']:
            with self.subTest(k=k):
                old = self.env[k]
                self.env[k] = np.zeros(16)
                self.assertEqual(self.proposals(), ({}, []))
                self.env[k] = old
        self.y[-1] = [1, 1]
        self.assertEqual(self.proposals(), ({}, []))
        self.y[-1] = [2, 1]
        self.assertEqual(self.proposals(), ({}, []))

    def test_slew_fit_uses_held_training_samples_only(self):
        e = self.env
        for start in (0, 8):
            e['io_prev'][start:start+4] = [-1., 1., -1., 1.]
            e['io_prev2'][start:start+4] = 0.
        e['io_prev2'][8:12] = -10*e['io_prev'][8:12]
        for mode, expected in [('series_branch', 1.), ('series_port', 1.)]:
            rules, audit = self.proposals(mode)
            self.assertEqual(audit[0]['slew_limit'], expected)
            self.assertEqual(audit[0]['slew_samples'], 4)
            for key, expr in rules.items():
                np.testing.assert_array_equal(evaluate(expr, e), self.y[:, key[0]] == 2)
        e['io_prev2'][:4] = e['io_prev'][:4]
        self.assertEqual(self.proposals('series_port'), ({}, []))

    def test_crossing_and_abrupt_step(self):
        from portswitch_sr.series_path import _path

        expr = _path(1, 2, 'io_prev', ['upper_prev', 'lower_prev'], True, True, ('port', 1.))
        e = {key: value[:6] for key, value in self.env.items()}
        e['G1_prev'] = e['G2_prev'] = np.ones(6)
        e['io_prev'] = np.array([-.1, -.1, -.5, -.0, .1, -.1])
        e['io_prev2'] = np.array([-.4, -2., -1., 0., .4, -1.1])
        expected = [False, True, True, True, True, False]
        np.testing.assert_array_equal(evaluate(expr, e), expected)
        for name in ('io_prev', 'io_prev2'):
            e[name] = -e[name]
        np.testing.assert_array_equal(evaluate(expr, e), np.logical_not(expected))

    def test_unsigned_port_abstains(self):
        self.spec['reverse'] = []
        self.assertEqual(self.proposals(), ({}, []))
