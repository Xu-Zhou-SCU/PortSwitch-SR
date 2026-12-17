"""Check the two-history grammar, ordering and optional search integration."""
import unittest
import numpy as np

from portswitch_sr.rates import rate_atoms
from portswitch_sr.physics import evaluate, Trace
from portswitch_sr.search import fit
from portswitch_sr.sweep import _validate_config


class RateTests(unittest.TestCase):
    def test_zero_tie_and_independent_gains(self):
        names = ['ice1_prev', 'ice1_prev2', 'ice2_prev', 'ice2_prev2']
        expr = list(rate_atoms(names, [[2, 1], [2, 1]], 'paired'))
        self.assertEqual(len(expr), 2)
        x = np.array([[0., 0., -0., 1.], [0., 1., 1., 0.], [2., 1., 1., .5],
                      [1., 1., -2., 1.], [1., 3., 1., 2.]])
        for m in [x, x * [-.5, -.5, 4., 4.]]:
            env = dict(zip(names, m.T))
            np.testing.assert_array_equal(evaluate(expr[0], env), [0, 1, 0, 0, 1])
            np.testing.assert_array_equal(evaluate(expr[1], env), [0, 0, 0, 1, 0])
        self.assertFalse(list(rate_atoms(names[:-1], [[2, 1]], 'paired')))

    def test_local(self):
        env = {'io_prev': np.array([2., 0., 3.]), 'io_prev2': np.array([1., 1., 1.]),
               'G1_prev': np.ones(3), 'G1_prev2': np.zeros(3)}
        a, b = rate_atoms(list(env), [], 'local')
        np.testing.assert_array_equal(evaluate(a, env), [0, 1, 0])
        np.testing.assert_array_equal(evaluate(b, env), [0, 1, 1])

    def test_fit_and_invalid_plans(self):
        names = [f'{kind}{j}_prev{lag}' for kind in ('ice', 'vce')
                 for j in [1, 2] for lag in ['', '2']]
        X = np.random.default_rng(19).normal(size=(48, len(names)))
        d = Trace(X, names, (X[:, :2] > 0).astype(int), ['S1', 'S2'], np.repeat([0, 1], 24))
        cfg = dict(iterations=0, steps=1, symmetries=[dict(channels=[2, 1])])
        for name in ['local', 'paired', 'off']:
            model, _ = fit(d, relative_rates=name, **cfg)
            self.assertEqual(model['search'].get('relative_rates', 'off'), name)
        for mode in ['paired', 'invalid']:
            with self.assertRaises(ValueError):
                _validate_config(d, {'relative_rates': mode})
            with self.assertRaises(ValueError):
                fit(d, relative_rates=mode, iterations=0)
