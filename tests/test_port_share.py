"""Signed balances, chronology and integration with the compact role search."""
import unittest
from unittest.mock import patch

import numpy as np

from portswitch_sr.physics import Trace, evaluate, predict
from portswitch_sr.port_share import balances, share_atoms, validate_share
from portswitch_sr.search import fit, permute, transform
from portswitch_sr.sweep import _settings, _validate_config


LAW = ('io_prev', (('ice1_prev', 1), ('ice2_prev', -1)))


def histories(**signals):
    return {key + suffix: np.array(values, dtype=float)
            for key, values in signals.items() for suffix in ('_prev', '_prev2')}


def discover(env, spec=None):
    rows = len(next(iter(env.values())))
    mapping = permute(list(env), spec, len(spec['channels']))[0] if spec else {}
    return balances(env, np.zeros(rows, int), np.ones(rows, bool), [mapping])


class BalanceTests(unittest.TestCase):
    def test_reflection_requires_current_polarity(self):
        env = histories(ice1=[2, 3], ice2=[-1, 1], io=[3, 2])
        spec = dict(channels=[2, 1])
        self.assertEqual(discover(env, spec), [])
        self.assertEqual(discover(env, dict(spec, reverse=['io'])), [LAW])

    def test_both_rails_and_both_lags_required(self):
        env = histories(vce1=[3, 7], vce2=[2, 1], vce3=[7, 4], vce4=[8, 3],
                        Udcp1=[5, 8], Udcn1=[15, 7])
        spec = dict(channels=[4, 3, 2, 1], ports={'Udcp1': 'Udcn1', 'Udcn1': 'Udcp1'})
        self.assertEqual(discover(env, spec), [
            ('Udcn1_prev', (('vce3_prev', 1), ('vce4_prev', 1))),
            ('Udcp1_prev', (('vce1_prev', 1), ('vce2_prev', 1)))])
        env['Udcp1_prev2'][1] += 1
        self.assertEqual(len(discover(env)), 1)
        self.assertEqual(discover(env, spec), [])

    def test_orbit_closure_iterates_past_first_image(self):
        env = histories(ice1=[2, 4], ice2=[4, 7], ice3=[8, 9],
                        io1=[6, 11], io2=[12, 16], io3=[19, 18])
        spec = dict(channels=[2, 3, 1], ports={'io1': 'io2', 'io2': 'io3', 'io3': 'io1'})
        self.assertEqual(len(discover(env)), 2)
        self.assertEqual(discover(env, spec), [])

    def test_shortest_same_quantity_only(self):
        a, b, c = np.random.default_rng(52).normal(size=(3, 100))
        env = histories(ice1=a, ice2=b, ice3=c, io=a-b+c, udc=a-b)
        self.assertEqual(discover(env), [('io_prev', LAW[1] + (('ice3_prev', 1),))])
        env.update(histories(ice4=a+c))
        self.assertEqual(discover(env), [('io_prev', (('ice2_prev', -1), ('ice4_prev', 1)))])

    def test_support_boundary(self):
        a = np.zeros(100)
        a[0] = 1/256
        self.assertEqual(discover(histories(ice1=a, ice2=a-1, io=np.ones(100))), [])
        a[0] = np.nextafter(a[0], 1.)
        self.assertEqual(discover(histories(ice1=a, ice2=a-1, io=np.ones(100))), [LAW])

    def test_residual_limit_and_rows_beyond_screen(self):
        for power in (-20, 0, 20):
            scale = np.full(80, 2.**power)
            env = histories(ice1=.75*scale, ice2=-.25*scale, io=scale)
            env['ice1_prev'][-1] += scale[-1]/8192
            self.assertEqual(discover(env), [LAW])
            env['ice1_prev'][-1] += scale[-1]/65536
            self.assertEqual(discover(env), [])

    def test_small_group_has_its_own_scale(self):
        env = histories(ice1=[750, .75], ice2=[-250, -.25], io=[1000, 1])
        env['ice1_prev2'][1] += .001
        self.assertEqual(discover(env), [LAW])
        self.assertEqual(balances(env, [0, 1], [True, True], [{}]), [])

    def test_mask_excludes_nonfinite_rows_from_discovery(self):
        env = histories(io=[1, np.nan], ice1=[3, np.inf], ice2=[2, 1])
        self.assertEqual(balances(env, [0, 0], [True, False], [{}]), [LAW])

    def test_zero_missing_and_nonfinite(self):
        self.assertEqual(discover(histories(io=[0], ice1=[1], ice2=[1])), [])
        env = histories(io=[1], ice1=[3], ice2=[2])
        del env['io_prev2']
        self.assertEqual(discover(env), [])
        env['io_prev2'] = [np.nan]
        with self.assertRaises(ValueError):
            discover(env)
        many = {f'ice{j+1}': [j+1] for j in range(13)}
        with self.assertRaises(ValueError):
            discover(histories(io=[1], **many))

    def test_inconsistent_mappings_fail(self):
        env = histories(io=[1], ice1=[3], ice2=[2])
        for mapping in [{'io_prev': ('mul', -1., 'io_prev')},
                        {'ice1_prev2': 'ice2_prev2'}, {'io_prev': ('abs', 'io_prev')}]:
            with self.assertRaises(ValueError):
                balances(env, [0], [True], [mapping])

    def test_fitting_mask_must_cover_every_group(self):
        for mask in ([False, False], [True, False], [1, 1], [True]):
            with self.assertRaises(ValueError):
                balances({}, [0, 1], mask, [{}])
        with self.assertRaises(ValueError):
            balances({}, [0], [True], [])


class ContributionTests(unittest.TestCase):
    def test_strict_margin_and_repeated_laws(self):
        env = histories(io=[1022, 1022, 1022, 0], ice1=[513, 514, 508, -0.],
                        ice2=[-509, -508, -514, 0.])
        atoms = list(share_atoms([LAW, LAW], 'level'))
        self.assertEqual(len(atoms), 4)
        np.testing.assert_array_equal(evaluate(atoms[0], env), [0, 1, 0, 0])
        np.testing.assert_array_equal(evaluate(atoms[1], env), [0, 0, 1, 0])
        # Both residuals are 2 at the first sample. The first local
        # margin is exactly 2 while the second is only 1020 / 512.
        np.testing.assert_array_equal(evaluate(atoms[2], env), [1, 1, 0, 0])
        mapping, _ = permute(list(env), dict(channels=[2, 1], reverse=['io']), 2)
        for j in (0, 1):
            np.testing.assert_array_equal(evaluate(transform(atoms[j], mapping), env),
                                          evaluate(atoms[j+2], env))

    def test_motion_margin_uses_both_samples_before_cancellation(self):
        env = histories(io=[2, 2, 2], ice1=[2, 2, 2], ice2=[0, 0, 0])
        env['ice1_prev2'] = np.array([1., 3., 1.999])
        atoms = list(share_atoms([LAW], 'motion'))
        self.assertEqual(len(atoms), 8)
        np.testing.assert_array_equal(evaluate(atoms[2], env), [1, 0, 0])
        np.testing.assert_array_equal(evaluate(atoms[3], env), [0, 1, 0])
        with self.assertRaises(ValueError):
            list(share_atoms([LAW], 'off'))


class SearchIntegrationTests(unittest.TestCase):
    def setUp(self):
        a, b, u, v = np.random.default_rng(27).normal(size=(4, 81))
        env = {}
        for suffix, segment in [('_prev', slice(1, None)), ('_prev2', slice(None, -1))]:
            for key, values in zip(('ice1', 'ice2', 'vce1', 'vce2', 'io'), (a, b, u, v, a-b)):
                env[key + suffix] = values[segment]
        x = np.column_stack(list(env.values()))
        self.data = Trace(x, list(env), (x[:, :2] > 0).astype(np.int8),
                          ['S1', 'S2'], np.repeat([0, 1], 40))
        self.cfg = dict(iterations=0, steps=2, role_pool='compact', gap=2,
                        symmetries=[dict(channels=[2, 1], reverse=['io'])])

    def test_off_is_backward_compatible(self):
        baseline = fit(self.data, **self.cfg)
        self.assertEqual(baseline, fit(self.data, port_share='off', **self.cfg))
        self.assertNotIn('port_share', baseline[0]['search'])
        self.assertNotIn('port_share', baseline[1])

    def test_fit_and_sweep_reject_unsupported_options(self):
        for opts in [dict(port_share='other'), dict(port_share='level', role_pool='joint'),
                     dict(port_share='motion', symmetries=[])]:
            config = dict(self.cfg, **opts)
            with self.assertRaises(ValueError):
                _validate_config(self.data, config)
            with self.assertRaises(ValueError):
                fit(self.data, **config)
        with self.assertRaises(ValueError):
            validate_share('motion', 'compact', [])

    def test_sweep_plan_and_minimal_training(self):
        methods = {k: dict(port_share=k) for k in ('level', 'motion')}
        configs, seeds = _settings(self.data, dict(common=self.cfg, seeds=[27], methods=methods))
        self.assertEqual(seeds, [27])
        for mode, n in [('level', 4), ('motion', 8)]:
            model, report = fit(self.data, seed=seeds[0], **configs[mode])
            self.assertEqual(model['search']['port_share'], mode)
            self.assertEqual(report['port_share'], dict(mode=mode, balances=[LAW], atoms=n))
            np.testing.assert_array_equal(predict(model, self.data.X), self.data.y)

    def test_pooled_search_can_select_a_guarded_contribution(self):
        d = self.data
        branch = d.X[:, d.names.index('ice1_prev')]
        half_port = .5 * d.X[:, d.names.index('io_prev')]
        on = branch - half_port > (abs(branch) + abs(half_port)) / 512
        d.y[:] = on[:, None]
        model, report = fit(d, tune=False, port_share='level', **self.cfg)
        expected = list(share_atoms([LAW], 'level'))
        for channel, rule in zip(d.channels, model['rules']):
            self.assertIn(rule, expected)
            self.assertTrue(report[channel + '.on']['role_pool']['replaced'])
        np.testing.assert_array_equal(predict(model, d.X), d.y)

    def test_discovery_excludes_gap_validation_and_labels(self):
        d = self.data
        valid = d.split(.2, 2)
        fit_rows = ~valid
        for lag in (1, 2):
            fit_rows[lag:] &= ~(valid[:-lag] & (d.group[lag:] == d.group[:-lag]))
        self.assertTrue(np.any(~fit_rows & ~valid))
        d.X[~fit_rows, d.names.index('io_prev2')] += 500.
        d.y[:] = 1 - d.y
        with patch('portswitch_sr.port_share.balances', wraps=balances) as detect:
            _, report = fit(d, blocks=2, port_share='motion', **self.cfg)
        detect.assert_called_once()
        np.testing.assert_array_equal(detect.call_args.args[2], fit_rows)
        self.assertEqual(report['port_share']['balances'], [LAW])

    def test_no_balances_no_invented_atoms(self):
        self.data.X[:, self.data.names.index('io_prev2')] = 0.
        _, report = fit(self.data, port_share='level', **self.cfg)
        self.assertEqual(report['port_share'], dict(mode='level', balances=[], atoms=0))
