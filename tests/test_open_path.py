import unittest

import numpy as np

from portswitch_sr.open_path import _conductance, _identities, _trial
from portswitch_sr.physics import depth, evaluate, op
from portswitch_sr.response import _rebalance
from portswitch_sr.search import fit
from portswitch_sr.sweep import _validate_config


class OpenPathTests(unittest.TestCase):
    def setUp(self):
        self.fit = np.arange(24) < 18
        self.valid = ~self.fit
        rng = np.random.default_rng(34)
        self.env = {f'{name}{j}_prev': rng.normal(size=24)
                    for j in range(1, 6) for name in ('ice', 'vce')}
        self.env.update({f'G{j}': np.ones(24) for j in range(1, 4)})
        e = self.env
        e['vce2_prev2'] = rng.normal(size=24)
        e['ice1_prev'] = e['ice2_prev'] + e['ice5_prev']
        e['vce4_prev'] = e['vce2_prev'] + e['vce3_prev'] - e['vce5_prev']
        e['rail_a_prev'] = e['vce1_prev'] + e['vce5_prev']
        e['rail_b_prev'] = rng.normal(size=24)
        self.rails = ['rail_a_prev', 'rail_b_prev']

    def test_voltage_and_current_identities_are_both_required(self):
        def paths():
            return list(_identities(self.env, 5, self.rails, self.fit, self.valid))
        self.assertEqual(paths(), [(2, 1, 3, 5, 4, *self.rails)])
        for key in ('ice1_prev', 'vce4_prev', 'rail_a_prev'):
            old = self.env[key].copy()
            self.env[key][-1] += .001
            self.assertFalse(paths())
            self.env[key] = old

    def test_slope_checks_gate_and_voltage_offset(self):
        e = self.env
        e.update(vfvd=np.full(24, .1), G1_prev=np.zeros(24))
        e['ice1_prev'] = .02*e['vce1_prev']
        e['ice4_prev'] = .03*(e['vce4_prev'] + e['vfvd'])
        for j, expected in [(1, .02), (4, .03)]:
            self.assertAlmostEqual(_conductance(e, j, self.fit, self.valid, 2), expected)
            e[f'ice{j}_prev'] += .1
            self.assertIsNone(_conductance(e, j, self.fit, self.valid, 2))

    def test_trial_satisfies_open_branch_balance(self):
        env = self.env
        env.update(io_prev=env['ice1_prev'], io_prev2=env['ice2_prev'], vfvd=.2)
        gj, gk, gl = .03, .02, .01
        a, c = 3., .4
        info = dict(path=[2, 1, 3, 5, 4, *self.rails], slopes=[gj, gk, gl], coefficients=[a, c])
        raw, scale = _trial(info, 'io_prev', .8)
        voltage = evaluate(raw, env)/scale
        load = abs(env['io_prev']+.8*(env['io_prev']-env['io_prev2']))
        flow = a*(load + gj*voltage) + c*(env[self.rails[1]]+.2) + .4
        np.testing.assert_allclose(gj*voltage+gl*(voltage+flow+.2),
                                   gk*(env[self.rails[0]]-voltage-flow), atol=1e-14)

    def test_boolean_reassociation_keeps_arithmetic_unchanged(self):
        x = op('add', op('add', 'ice1_prev', 1e16), -1e16)
        expr = op('pos', x)
        for j in range(20):
            expr = op('or', expr, op('and', op('gt', 'vce3_prev', j+1.), op('neg', 'vce2_prev')))
        balanced = _rebalance(expr)
        self.assertLess(depth(balanced), depth(expr))
        self.assertIs(_rebalance(x), x)
        np.testing.assert_array_equal(evaluate(balanced, self.env), evaluate(expr, self.env))

    def test_switches_are_boolean(self):
        for kw in (dict(x_rebalance=1), dict(x_open_path='true')):
            with self.assertRaises(ValueError):
                fit(None, **kw)
            with self.assertRaises(ValueError):
                _validate_config(None, kw)
