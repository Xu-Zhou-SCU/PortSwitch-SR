"""Training-only electrical law selection, rejection and zero polarity."""
import unittest

import numpy as np

from portswitch_sr.physics import evaluate
from portswitch_sr.quant_roles import _orbits, _rule, calibrate_roles, validate_quant
from portswitch_sr.search import permute, transform


class QuantRolesTests(unittest.TestCase):
    def setUp(self):
        self.fit = np.arange(20) < 16
        self.check = ~self.fit
        self.data = {'vfvd': np.full(20, 1e-4)}
        for j in (1, 2):
            for lag in ('prev', 'prev2'):
                self.data[f'ice{j}_{lag}'] = np.tile([1e-6, -.005], 10)
                self.data[f'vce{j}_{lag}'] = np.tile([.5, -.1001], 10)

    def solve(self):
        return calibrate_roles(self.data, [[2, 1]], self.fit, self.check, 1e-6, 4, 'role')

    def test_closure_and_options(self):
        self.assertEqual(list(_orbits([[2, 3, 1, 4, 5], [1, 2, 3, 5, 4]])),
                         [[1, 2, 3], [4, 5]])
        with self.assertRaises(ValueError):
            list(_orbits([[0, 1]]))
        validate_quant('off', [], 'off', 0.)
        for args in [('role', [], 'series_trend', 1e-5), ('joint', [{}], 'off', 1e-5),
                     ('joint', [{}], 'series_trend', 0.), ('guess', [{}], 'series_trend', 1e-5)]:
            with self.assertRaises(ValueError):
                validate_quant(*args)

    def test_fit_and_exact_exchange(self):
        rules, (info,) = self.solve()
        self.assertTrue(info['applied'])
        self.assertAlmostEqual(info['reverse']['g'], .05)
        self.assertAlmostEqual(info['blocking']['g'], 2e-6)
        self.assertEqual(info['blocking']['shift'], 0)
        mapping, _ = permute(self.data, dict(channels=[2, 1]), 2)
        for name, expr in rules.items():
            self.assertEqual(transform(expr, mapping), rules[mapping[name]])

    def test_abstain_on_any_lag(self):
        self.data['ice2_prev2'][-1] *= .9
        rules, (info,) = self.solve()
        self.assertFalse(rules)
        self.assertFalse(info['applied'])
        del self.data['ice2_prev2']
        self.assertEqual(self.solve()[1][0]['reason'], 'missing history')

    def test_measured_zero_is_protected(self):
        self.data['ice1_prev'][0] = 0.
        self.data['vce1_prev'][0] = .001
        rules, (info,) = self.solve()
        self.assertFalse(rules)
        self.assertEqual(info['reason'], 'measured zero conflict')

    def test_signed_zero_and_residual(self):
        env = dict(i=np.array([0., -0., -0., 0., 1e-7, 1e-7, 1.1e-6]),
                   v=np.array([.01, -4e-7, .01, -.01, .055, .20, .55]), vfvd=0.)
        for mode in ('role', 'joint'):
            expr = _rule('i', 'v', dict(g=2e-6, shift=0), dict(g=.05, shift=1), 1e-6, mode)
            y = evaluate(expr, env)
            np.testing.assert_allclose(y, [2e-8, -2e-8, 0., 0., 1e-7 if mode == 'role' else 1.1e-7,
                                           1e-7, 1.1e-6], atol=1e-20)
            self.assertTrue(np.signbit(y[2]))
            self.assertFalse(np.signbit(y[3]))
