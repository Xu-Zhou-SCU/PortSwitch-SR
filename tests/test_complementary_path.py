"""Carrier direction on rising and held commands, in mirrored coordinates."""
import unittest

import numpy as np

from portswitch_sr.path_pairs import pair_paths
from portswitch_sr.physics import Trace, evaluate


class ComplementaryPathTests(unittest.TestCase):
    def setUp(self):
        gate = np.tile(np.repeat([1., 0.], 4), 2)
        held = np.tile([0., 0., 1., 1.], 4)
        prior = np.where(held, gate, 1-gate)
        current = np.tile([-2., -.5, -5., -3.], 4)
        port = np.where(gate, current, -current)
        self.env = dict(G1=gate, G2=1-gate, G1_prev=prior, G2_prev=1-prior,
                        io_prev=port, io_prev2=port.copy())
        paths = np.tile([1, 2, 1, 2], 4)
        self.y = np.column_stack([np.where(gate, paths, 0), np.where(gate, 0, paths)])
        self.old = {(0, 'igbt'): 1., (1, 'igbt'): 1.}
        self.spec = dict(channels=[2, 1], reverse=['io'])

    def fit(self, mode='held_port', eps=1., depth=25):
        t = Trace(np.column_stack(list(self.env.values())), list(self.env),
                  self.y, ['S1', 'S2'], np.zeros(len(self.y)))
        train = np.arange(len(self.y)) < 8
        return pair_paths(t, {}, self.old, [self.spec], mode, 4, 6, depth,
                          train=train, valid=~train, eps_i=eps, support=2)

    def test_training_midpoint_and_mirror(self):
        self.env['io_prev'][10] = -4.1
        changes, audit = self.fit()
        self.assertEqual(audit[0]['held_cut'], -4.)
        self.assertEqual(audit[0]['rise_cut'], -1.)
        self.assertEqual(audit[0]['repaired'], 8)
        for key, term in changes.items():
            mask = self.y[:, key[0]] > 0
            np.testing.assert_array_equal(evaluate(term, self.env)[mask], self.y[mask, key[0]] == 2)
        flipped = {k: (-v if k.startswith('io') else 1-v) for k, v in self.env.items()}
        a, b = changes.values()
        np.testing.assert_array_equal(evaluate(a, self.env), evaluate(b, flipped))

    def test_partition_prefers_supported_margin_on_a_tie(self):
        self.old = {(0, 'igbt'): ('gt', 'io_prev', ('where', ('pos', 'G1_prev'), -3.5, -1.)),
                    (1, 'igbt'): ('gt', ('where', ('pos', 'G2_prev'), 3.5, 1.), 'io_prev')}
        self.assertEqual(self.fit(), ({}, []))
        result, audit = self.fit('margin_port')
        self.assertEqual(audit[0]['repaired'], 0)
        self.assertEqual(audit[0]['held_cut'], -4.)
        self.env['io_prev'][3] = -3.75
        self.assertFalse(evaluate(self.old[0, 'igbt'], self.env)[3])
        self.assertTrue(evaluate(result[0, 'igbt'], self.env)[3])

    def test_partition_requires_validation_agreement_and_support(self):
        self.y[8, 0] = 2
        self.assertEqual(self.fit('margin_port'), ({}, []))
        self.y[8, 0] = 1
        self.env['G1_prev'][0] = self.env['G2_prev'][0]
        self.assertEqual(self.fit('margin_port'), ({}, []))

    def test_rising_only_preserves_held(self):
        changes, audit = self.fit('edge_port')
        self.assertIsNone(audit[0]['held_cut'])
        self.assertEqual(audit[0]['repaired'], 4)
        for key, term in changes.items():
            held = self.env[f'G{key[0]+1}_prev'] > 0
            self.assertTrue(np.all(evaluate(term, self.env)[held] == 1))

    def test_reject_unverified_pair(self):
        self.assertEqual(self.fit(eps=0), ({}, []))
        self.assertEqual(self.fit(depth=2), ({}, []))
        self.y[8, 0] = 2
        self.assertEqual(self.fit(), ({}, []))
        self.y[8, 0] = 1
        self.spec['reverse'] = []
        self.assertEqual(self.fit(), ({}, []))

    def test_unseen_gate_pattern_keeps_prior(self):
        changes, _ = self.fit()
        expr = changes[0, 'igbt']
        for key, src in [('G2', 'G1'), ('G2_prev', 'G1_prev')]:
            env = dict(self.env)
            env[key] = env[src].copy()
            self.assertTrue(np.all(evaluate(expr, env)[env['G1'] > 0] == 1))
        self.env['G2_prev'][0] = self.env['G1_prev'][0]
        self.assertEqual(self.fit(), ({}, []))

    def test_held_overlap_and_zero_gain(self):
        self.env['io_prev'][2] = -1.
        self.assertEqual(self.fit(), ({}, []))
        self.env['io_prev'][2] = -5.
        self.old, _ = self.fit()
        self.assertEqual(self.fit(), ({}, []))
