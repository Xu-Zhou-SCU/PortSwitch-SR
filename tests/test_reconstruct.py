import unittest

import numpy as np

from portswitch_sr.physics import depth, evaluate, op
from portswitch_sr.reconstruct import reconstruct


class ReconstructionTest(unittest.TestCase):
    def setUp(self):
        self.fit = np.arange(12) < 8
        self.env = {'vfvd': np.full(12, 1/64)}
        for lag, offset in (('', 0), ('2', 1/32)):
            i = np.arange(4, 16)/32+offset
            j = np.full_like(i, 1/64)
            self.env['ice9_prev'+lag] = i
            self.env['ice2_prev'+lag] = j
            self.env['vce9_prev'+lag] = 4*i+self.env['vfvd']
            self.env['io_prev'+lag] = i-j
        self.rule = op('gt', op('mul', 2., 'io_prev'), .5)
        self.eps = 1e-6

    def proposal(self, limit=30, y=None):
        if y is None:
            y = evaluate(self.rule, self.env) > .5
        return reconstruct([self.rule], self.env, y[:, None], np.zeros(12), self.fit,
                           ~self.fit, (), self.eps, 4, limit)

    def test_forward_estimate_vetoes_only_and_uses_fit_coefficient(self):
        # Small validation changes may veto a law but cannot fit its slope.
        self.env['vce9_prev'][~self.fit] += self.eps
        out, logs = self.proposal()
        info = logs[0][0]
        self.assertEqual(info['conductance'], {'ice9_prev': .25})
        self.assertEqual(dict(info['kcl']), {'ice2_prev': -1, 'ice9_prev': 1})
        self.assertEqual(info['fit_gain'], 0)
        self.assertEqual(info['validation_gain'], 0)
        self.assertLessEqual(depth(out[0]), 30)
        trial = dict(self.env, io_prev=np.full(12, .26))
        measured = evaluate(self.rule, trial)
        updated = evaluate(out[0], trial)
        self.assertTrue(np.all(measured == 1))
        self.assertTrue(np.all(updated == (self.env['io_prev'] > .25)))
        # A contradictory voltage cannot turn an original OFF into an ON.
        trial['io_prev'][:] = .24
        self.assertFalse(evaluate(out[0], trial).any())

    def test_original_measurement_for_out_of_range_voltage(self):
        out, _ = self.proposal()
        trial = dict(self.env, vce9_prev=np.full(12, -2.))
        np.testing.assert_array_equal(evaluate(out[0], trial), evaluate(self.rule, trial))

    def test_increment_uses_both_lags_and_depth_limit_is_respected(self):
        self.rule = op('gt', op('mul', -2., op('sub', 'io_prev', 'io_prev2')), .075)
        out, logs = self.proposal()
        self.assertTrue(logs[0])
        changed = dict(self.env, io_prev2=self.env['io_prev2']+.01)
        self.assertTrue(evaluate(self.rule, changed).all())
        self.assertFalse(evaluate(out[0], changed).any())
        self.assertEqual(self.proposal(limit=3), ([self.rule], [[]]))

    def test_new_false_off_disqualifies_on_either_window(self):
        for j in (2, 10):
            with self.subTest(row=j):
                self.setUp()
                self.rule = op('gt', op('mul', 2., 'io_prev'),
                               float(2*self.env['io_prev'][j]-self.eps/4))
                self.env['vce9_prev'][j] -= self.eps
                self.assertEqual(self.proposal(), ([self.rule], [[]]))
                # The same veto can be accepted if it fixes a false ON.
                truth = evaluate(self.rule, self.env) > .5
                truth[j] = False
                out, logs = self.proposal(y=truth)
                self.assertEqual(logs[0][0]['fit_gain' if self.fit[j] else 'validation_gain'], 1)
                np.testing.assert_array_equal(evaluate(out[0], self.env), truth)

    def test_abstains_on_invalid_evidence(self):
        for key in ('io_prev', 'ice9_prev2', 'vce9_prev', 'vce9_prev2'):
            with self.subTest(input=key):
                self.setUp()
                self.env[key][-1] += .01
                self.assertEqual(self.proposal(), ([self.rule], [[]]))
        self.setUp()
        self.env['io3_prev'] = self.env['io_prev']
        self.assertEqual(self.proposal(), ([self.rule], [[]]))
        self.setUp()
        self.eps = 0.
        self.assertEqual(self.proposal(), ([self.rule], [[]]))

    def test_unchanged_direct_or_sign_checks(self):
        for current in ('io_prev', op('mul', -1, 'io_prev')):
            self.rule = op('pos', current)
            self.assertEqual(self.proposal(), ([self.rule], [[]]))
