import itertools
import unittest
from unittest.mock import patch

import numpy as np

from portswitch_sr.dual_ports import directions, fit_ports
from portswitch_sr.physics import Trace, evaluate, predict
from portswitch_sr.port_direction import direction_atoms, voltage_signs
from portswitch_sr.role_pool import pool_roles
from portswitch_sr.search import fit, pack, permute, transform
from portswitch_sr.sweep import _validate_config


class DirectionTests(unittest.TestCase):
    def setUp(self):
        a, b, i, j = np.random.default_rng(320).normal(size=(4, 241))
        self.env = {}
        for lag, rows in [('_prev', slice(1, None)), ('_prev2', slice(None, -1))]:
            for k, x in dict(vce1=a, vce2=b, ice1=i, ice2=j, io=i-j, udc=a+b).items():
                self.env[k+lag] = x[rows]
        self.spec = dict(channels=[2, 1], reverse=['io'])
        self.cfg = dict(iterations=0, tune=False, gap=2, steps=3, blocks=2,
                        role_pool='compact', symmetries=[self.spec])
        self.data = Trace(np.column_stack(list(self.env.values())), list(self.env),
                          np.column_stack([b[1:] > a[1:], a[1:] > b[1:]]).astype(np.int8),
                          ['S1', 'S2'], np.repeat([0, 1], 120))
        self.mapping = permute(self.data.names, self.spec, 2)[0]
        self.info = fit_ports(self.env, self.data.group, 2, [self.mapping])

    def test_vote_agreement_ties_and_conflicts(self):
        info = dict(lines=['io'], pairs={'io': [(0, 1, 1), (2, 3, 1)]}, voltage=list('abcd'))
        rows = np.array(list(itertools.product([-1., -0., 0., 1.], repeat=4)))
        for lag in ('_prev', '_prev2'):
            x = {k+lag: v for k, v in zip(info['voltage'], rows.T)}
            high, low = [evaluate(e, x) for e in voltage_signs(info, 'io', lag)]
            self.assertFalse((np.logical_and(high, low)).any())
            np.testing.assert_array_equal(high.astype(int)-low, directions(
                info, rows, skip_ties=True).ravel())
        with self.assertRaises(ValueError):
            voltage_signs(info, 'io', '')

    def test_time_order_and_simultaneous_polarity(self):
        atoms = list(direction_atoms(self.info))
        self.assertEqual(len(atoms), 18)
        y = [evaluate(e, self.env) for e in atoms]
        for k, q in enumerate([1, 0, 2, 3, 5, 4, *range(6, 16), 17, 16]):
            np.testing.assert_array_equal(evaluate(transform(atoms[k], self.mapping), self.env), y[q])
        u, old = (self.env['vce2'+s]-self.env['vce1'+s] for s in ('_prev', '_prev2'))
        i, past = self.env['io_prev'], self.env['io_prev2']
        for k, value in enumerate([u*i, old*past, u*old, u*past, old*i, i*past]):
            m = [2, 6, 8, 10, 12, 14][k]
            np.testing.assert_array_equal(y[m], value > 0)
            np.testing.assert_array_equal(y[m+1], value < 0)
        np.testing.assert_array_equal(y[16], (u > 0) & (old < 0))
        np.testing.assert_array_equal(y[17], (u < 0) & (old > 0))

    def test_zero_tiny_and_large(self):
        data = dict(self.env)
        v = np.array([np.finfo(float).max, np.nextafter(0., 1.), 0., -0.])
        data.update(vce2_prev=v, vce1_prev=-v, io_prev=v)
        atoms = list(direction_atoms(self.info))
        with np.errstate(all='raise'):
            np.testing.assert_array_equal(evaluate(atoms[2], data), [1, 1, 0, 0])
            np.testing.assert_array_equal(evaluate(atoms[3], data), [0, 0, 0, 0])

    def test_search_and_backward_compatibility(self):
        default = fit(self.data, **self.cfg)
        self.assertEqual(default, fit(self.data, port_direction='off', **self.cfg))
        self.assertNotIn('port_direction', default[1])
        model, report = fit(self.data, port_direction='flow', **self.cfg)
        np.testing.assert_array_equal(predict(model, self.data.X), self.data.y)
        self.assertEqual(report['port_direction']['atoms'], 18)
        for channel in self.data.channels:
            audit = report[channel+'.on']['role_pool']['port_direction']
            self.assertLessEqual(audit['after'][2], audit['before'][2])
            self.assertEqual(audit['after'][:2], (0, 0))

    def test_inference_excludes_validation_gap_and_targets(self):
        d = self.data
        valid = d.split(.2, 2)
        use = ~valid
        for lag in (1, 2):
            use[lag:] &= ~(valid[:-lag] & (d.group[lag:] == d.group[:-lag]))
        self.assertTrue((~use & ~valid).any())
        d.X[~use, d.names.index('io_prev2')] += 12.
        d.y[:] = 1-d.y
        with patch('portswitch_sr.dual_ports.fit_ports', wraps=fit_ports) as detect:
            _, report = fit(d, port_direction='flow', **self.cfg)
        detect.assert_called_once()
        columns, group, _, _ = detect.call_args.args
        np.testing.assert_array_equal(group, d.group[use])
        self.assertEqual(set(columns), set(self.env))
        for k, v in columns.items():
            np.testing.assert_array_equal(v, self.env[k][use])
        self.assertEqual(report['port_direction']['pairs'], self.info['pairs'])

    def test_mapped_regression_veto(self):
        # A locally better predicate introduces an error only on the swapped validation row.
        x = {'A': np.array([0, 1, 1]), 'B': np.array([0, 0, 0])}
        bits = lambda e: pack(np.broadcast_to(evaluate(e, x), 3) > .5)
        jobs = {(0, 'on'): (3, 4, 6, {}), (1, 'on'): (3, 4, 4, {})}
        select = pool_roles(jobs, [({'A': 'B', 'B': 'A'}, [2, 1])], bits, 3,
                            'compact', 0, 2, 12, [(bits('A'), 'A')], shield=True)
        original = dict(expr=1, nodes=1)
        result, audit = select(0, original)
        self.assertIs(result, original)
        self.assertEqual(audit['rejected'], 1)

    def test_bad_plans_and_unmatched_physics(self):
        for change in [dict(port_direction='unknown'), dict(role_pool='joint'),
                       dict(symmetries=[])]:
            cfg = {**self.cfg, 'port_direction': 'flow', **change}
            with self.assertRaises(ValueError):
                _validate_config(self.data, cfg)
            with self.assertRaises(ValueError):
                fit(self.data, **cfg)
        self.data.X[:, self.data.names.index('io_prev2')] = 0.
        with self.assertRaises(ValueError):
            fit(self.data, port_direction='flow', **self.cfg)
