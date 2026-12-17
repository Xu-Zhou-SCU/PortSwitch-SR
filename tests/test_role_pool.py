"""Cross-role training must preserve input orientation and outer-fold isolation."""
import unittest
from unittest.mock import patch

import numpy as np

from portswitch_sr.physics import Trace, evaluate, predict
from portswitch_sr.role_pool import pool_roles
from portswitch_sr.search import fit, pack, permute
from portswitch_sr.sweep import _validate_config


class RolePoolTests(unittest.TestCase):
    def setUp(self):
        self.names = [f'{kind}{j}_prev{lag}' for kind in ('ice', 'vce')
                      for j in [1, 2] for lag in ['', '2']] + ['io_prev', 'io_prev2']
        x = np.random.default_rng(20).normal(size=(54, len(self.names)))
        self.data = Trace(x, self.names, (x[:, [0, 2]] > 0).astype(int),
                          ['S1', 'S2'], np.repeat([0, 1], 27))
        self.spec = dict(channels=[2, 1], reverse=['io'])
        self.cfg = dict(iterations=0, steps=3, symmetries=[self.spec])

    def test_off_by_default(self):
        original, log = fit(self.data, **self.cfg)
        self.assertEqual((original, log), fit(self.data, role_pool='off', **self.cfg))
        self.assertNotIn('role_pool', original['search'])

    def test_invalid(self):
        for opts in [dict(role_pool='joint'), dict(role_pool='protected'),
                     dict(role_pool='unknown', symmetries=[self.spec])]:
            with self.assertRaises(ValueError):
                _validate_config(self.data, opts)
            with self.assertRaises(ValueError):
                fit(self.data, iterations=0, **opts)

    def test_all_modes_use_observed_roles(self):
        for mode in ('joint', 'protected', 'conduction', 'compact'):
            model, report = fit(self.data, role_pool=mode, **self.cfg)
            self.assertEqual(model['search']['role_pool'], mode)
            for key in ('S1.on', 'S2.on'):
                self.assertEqual(report[key]['role_pool']['roles'], 2)
            np.testing.assert_array_equal(predict(model, self.data.X), self.data.y)

    def test_native_guard_rejects_a_better_pooled_score(self):
        # Native validation rows are 00, swapped validation rows are 11.
        # A joint proposal that fixes both mapped rows breaks one native row.
        env = {'G1': np.array([0, 0, 0, 1]), 'G2': np.array([0, 0, 1, 1])}
        jobs = {(0, 'on'): (3, 12, 0, {}), (1, 'on'): (3, 12, 12, {})}
        def bits(expr):
            return pack(np.broadcast_to(evaluate(expr, env), 4) > .5)
        mappings = [permute(list(env), dict(channels=[2, 1]), 2)]
        original = dict(expr=0, nodes=1)
        for mode in ('joint', 'protected', 'compact'):
            with patch('portswitch_sr.search.candidate_set', return_value=['G1']):
                choose = pool_roles(jobs, mappings, bits, 4, mode, 2, 3, 12, [])
                pick, note = choose(0, original)
            self.assertEqual(note['replaced'], mode == 'joint')
            self.assertEqual(pick['expr'], 'G1' if mode == 'joint' else 0)
            if mode == 'joint':
                self.assertEqual(pick['validation_errors'], 1)
            else:
                self.assertEqual(note['rejected'], 1)

    def test_carrier_is_always_native(self):
        names = self.names + ['G1', 'G2']
        d = Trace(np.column_stack((self.data.X, np.ones((54, 2)))), names,
                  self.data.y + 1, self.data.channels, self.data.group)
        for mode in ('conduction', 'compact'):
            _, report = fit(d, role_pool=mode, **self.cfg)
            for j in (1, 2):
                self.assertEqual(report[f'S{j}.igbt']['counts']['symmetry'], 0)
                self.assertIn('role_pool', report[f'S{j}.on'])

    def test_signed_zero_and_disjoint_masks(self):
        env = {'io_prev': np.array([-0., 0., 1.]), 'io_prev2': np.array([0., -0., -1.])}
        jobs = {(0, 'on'): (1, 4, 5, {}), (1, 'on'): (1, 4, 2, {})}
        mapping = permute(list(env), self.spec, 2)
        def bits(e):
            return pack(evaluate(e, env) > .5)
        atoms = [(bits(e), e) for e in [('signbit', 'io_prev'), ('signbit', 'io_prev2')]]
        with patch('portswitch_sr.search.candidate_set', return_value=[]) as build:
            pool_roles(jobs, [mapping], bits, 3, 'joint', 1, 1, 8, atoms)
        first = build.call_args_list[0].args
        self.assertEqual([b for b, _ in first[0]], [1 | 6 << 3, 6 | 1 << 3])
        self.assertEqual(first[1:3], (5 | 2 << 3, 1 | 1 << 3))
