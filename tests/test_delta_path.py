import unittest
from unittest.mock import patch

import numpy as np

from portswitch_sr.open_path import _checked_off, _delta_trial, _fit_delta, open_paths
from portswitch_sr.physics import evaluate, op


class DeltaPathTests(unittest.TestCase):
    def setUp(self):
        self.info = dict(path=[2, 1, 3, 5, 4, 'p_prev', 'n_prev'],
                         coefficients=[3., -.2], slopes=[.03, .02, .01])
        self.fit = np.arange(0, 12, 2)
        self.check = np.arange(12, 20, 2)
        self.beta = [.8, -.025]
        self.port = 'io_prev'
        rows = np.r_[self.fit, self.check]
        i = np.ones(20)
        i[rows] = -1.
        x = np.full(20, 2.)
        dx = np.linspace(.05, .2, len(x))
        u = np.cos(np.arange(len(x)))
        x[rows+1] += self.beta[0]*dx[rows]+self.beta[1]*u[rows]
        self.env = dict(io_prev=-x, io_prev2=dx-x, ice2_prev=i,
                        vce4_prev2=u, vce2_prev=np.ones(20), vfvd=np.zeros(20))

    def estimate(self):
        return _fit_delta(self.info, self.env, self.port, self.fit, self.check, 4, .9)

    def test_delta_uses_only_calibration_pairs(self):
        result = self.estimate()
        np.testing.assert_allclose(result['coefficients'], self.beta, atol=1e-13)
        self.assertEqual(result['fit']['pairs'], len(self.fit))
        self.assertEqual(result['check']['pairs'], len(self.check))
        self.assertLess(result['check']['rmse'], result['check']['base_rmse'])
        # The calibration coefficients do not use the inner validation labels.
        self.env['io_prev'][self.check+1] -= .0001
        self.assertEqual(result['coefficients'], self.estimate()['coefficients'])
        # Force the default forecast to be exact on the check pairs.
        x, prev = abs(self.env['io_prev']), abs(self.env['io_prev2'])
        self.env['io_prev'][self.check+1] = -(x+.9*(x-prev))[self.check]
        self.assertIsNone(self.estimate())

    def test_declines_missing_or_degenerate_evidence(self):
        self.env['ice2_prev'][self.fit[:3]+1] = -1.
        self.assertIsNone(self.estimate())
        self.env['ice2_prev'][self.fit+1] = 1.
        self.env['ice2_prev'][self.check+1] = 0.
        self.assertIsNone(self.estimate())
        self.env['ice2_prev'][self.check+1] = 1.
        self.env['vce4_prev2'][:] = 0.
        self.assertIsNone(self.estimate())
        del self.env['vce4_prev2']
        self.assertIsNone(self.estimate())

    def test_increment_preserves_the_local_balance(self):
        e = self.env
        numerator, scale = _delta_trial(self.info, self.port, self.beta)
        trial = evaluate(numerator, e)/scale
        current, voltage = e['ice2_prev'], e['vce2_prev']
        gj, gk, gl = self.info['slopes']
        change = (self.beta[0]*(abs(e['io_prev'])-abs(e['io_prev2']))
                  + self.beta[1]*e['vce4_prev2'])
        # Current displacement equals the change in both neighboring currents.
        di = gj*trial-current
        shifted = trial-voltage+self.info['coefficients'][0]*(change+di)
        np.testing.assert_allclose(di, -(gk+gl)*shifted, atol=1e-14)

    def test_sign_and_off_decisions_checked_beyond_positive_subset(self):
        rows = np.r_[self.fit, self.check]
        covered = np.zeros(20, dtype=bool)
        covered[rows] = True
        y = np.ones((20, 2), dtype=bool)
        args = (('vce2_prev', 1.), self.env, 2, rows, covered, y)
        self.assertIsNotNone(_checked_off(*args))
        self.env['ice2_prev'][rows[-1]+1] = -1.
        self.assertIsNone(_checked_off(*args))
        self.env['vce2_prev'][rows[-1]] = -1.
        self.env['vfvd'][rows[-1]] = 2.
        self.assertIsNone(_checked_off(*args))

    def test_no_path_and_invalid_mode(self):
        n = len(self.env[self.port])
        fit = np.arange(n) < 12
        args = (self.env, fit, ~fit, np.zeros(n), np.ones((n, 2), bool),
                op('pos', 'vce2_prev'), self.port, ('p_prev', 'n_prev'), 1e-6, 4)
        self.assertEqual(list(open_paths(*args, mode='delta')), [])
        with self.assertRaises(ValueError):
            list(open_paths(*args, mode='unknown'))

    def test_missing_voltage_retains_an_accepted_base_rule(self):
        e = self.env
        del e['vce4_prev2']
        e['p_prev'] = np.full(20, 100.)
        e['n_prev'] = np.ones(20)
        e['vce2_prev2'] = np.ones(20)
        e['io_prev2'] = e['io_prev'] + .25
        fit = np.arange(20) < 12
        domain = op('neg', 'ice2_prev')
        args = (e, fit, ~fit, np.zeros(20), np.ones((20, 2), bool),
                domain, self.port, ('p_prev', 'n_prev'), 1e-6, 4)
        # Supply a single calibrated domain. Pairing and both checks are real.
        with patch('portswitch_sr.open_path._identities', return_value=[self.info['path']]), \
             patch('portswitch_sr.open_path._calibrate', return_value=(domain, self.info)):
            base = list(open_paths(*args))
            self.assertEqual(len(base), 1)
            self.assertEqual(base, list(open_paths(*args, mode='delta')))


if __name__ == '__main__':
    unittest.main()
