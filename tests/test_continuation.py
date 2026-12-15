import unittest
import numpy as np

from portswitch_sr.balance import _separator, balance_edges, validate_rails
from portswitch_sr.guard import guard_x
from portswitch_sr.physics import evaluate
from portswitch_sr.search import fit


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.train = np.arange(8) < 6
        self.env = dict(G1=np.ones(8), G1_prev=np.ones(8), G2=np.zeros(8), G2_prev=np.zeros(8),
                        ice1_prev=np.zeros(8), ice1_prev2=np.zeros(8), io2_prev=np.zeros(8),
                        io3_prev=np.zeros(8), vfvd=np.ones(8), vce1_prev=np.full(8, .7),
                        vce1_prev2=np.full(8, .7))
        self.kw = dict(blocked=False, steps=0, support=2, max_depth=32, eps_u=0., eps_i=.01)

    def learn(self, mode='weak_limited', target=None):
        y = np.zeros(8, bool) if target is None else target
        return guard_x(1, 1, self.env, y, self.train, ~self.train, hold=mode, **self.kw)

    def test_slope_and_domain(self):
        rule, edits = self.learn()
        self.assertEqual(edits[0]['fit_gain'], 6)
        self.assertEqual(edits[0]['validation_gain'], 2)
        e = self.env
        e['vce1_prev2'][:2] = [.2, -3]  # small slope passes, excessive jump is ignored
        e['G2_prev'][2] = 1
        e['io3_prev'][3] = -.011
        e['ice1_prev'][4] = .01
        e['G1'][5] = e['G1_prev'][5] = 0
        e['vce1_prev'][6:] = [-1., -1.2]
        e['vce1_prev2'][6:] = [-1., -1.2]
        np.testing.assert_array_equal(evaluate(rule, e), [1, 0, 1, 1, 0, 1, 0, 1])

    def test_no_unsupported_edit(self):
        y = np.zeros(8, bool)
        for k in (0, -1):
            y[k] = True
            self.assertEqual(self.learn(target=y), (1, []))
            y[k] = False
        for key in ['G2_prev', 'vce1_prev2', 'vfvd', 'G1']:
            value = self.env.pop(key)
            self.assertEqual(self.learn(), (1, []))
            self.env[key] = value
        self.kw['max_depth'] = 8
        self.assertEqual(self.learn(), (1, []))
        with self.assertRaises(ValueError):
            fit(None, x_hold='unknown')

    def test_directional_correction_and_consensus(self):
        y = np.arange(8) % 2 == 0
        self.env['vce1_prev'][y] = 2.
        for mode in ('directional', 'level', 'agreement'):
            with self.subTest(mode=mode):
                rule, _ = self.learn(mode, y)
                np.testing.assert_array_equal(evaluate(rule, self.env), y)
        self.env['ice1_prev'][:] = 1.
        rule, _ = self.learn('agreement', y)
        np.testing.assert_array_equal(evaluate(rule, self.env), np.ones(8))


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.y = np.tile([True, False, True, False], 3)
        self.train = np.arange(12) < 8
        d = np.tile([1., 1., -1., -1.], 3)
        self.env = dict(G1=np.ones(12), G1_prev=np.zeros(12), G2=np.ones(12), G2_prev=np.zeros(12),
                        io_prev=np.ones(12), Uplus_prev=d+2, Uminus_prev=np.full(12, 2.),
                        vce1_prev=np.where(self.y, .2, -.2)-2*d)
        self.kw = dict(rails=['Uplus_prev', 'Uminus_prev'], span=4, support=2,
                       eps_i=.01, max_depth=32)

    def learn(self):
        return balance_edges(0, 1, self.env, self.y, self.train, ~self.train, **self.kw)

    def test_slope_is_fitted_and_duplicate_edges_are_deduplicated(self):
        rule, edits = self.learn()
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0]['coefficient'], 2)
        np.testing.assert_array_equal(evaluate(rule, self.env), self.y)
        self.env['io_prev'][0] = .01
        self.env['G1_prev'][2] = 1
        self.assertEqual(evaluate(rule, self.env)[:3].sum(), 0)
        self.env['io_prev'][0] = 1.
        self.env['G1_prev'][2] = 0.
        self.kw['rails'].reverse()
        flipped, edits = self.learn()
        self.assertEqual(edits[0]['coefficient'], -2)
        np.testing.assert_array_equal(evaluate(flipped, self.env), self.y)

    def test_strict_cut_and_class_support(self):
        v = np.array([1., np.nextafter(1., 2.)])
        _, k, positive, cut = _separator(v, np.zeros(2), np.array([True, False]), 3)
        self.assertEqual((k, positive, cut), (0, False, 1.))
        self.assertIsNone(_separator(v*0, np.zeros(2), np.array([True, False]), 3))
        self.kw['support'] = 5
        self.assertEqual(self.learn(), (0, []))
        self.kw['support'] = 2
        self.y[-1] = True
        self.assertEqual(self.learn(), (0, []))

    def test_declared_voltage_pair(self):
        validate_rails(self.env, self.kw['rails'], 4)
        for pair in [['Uplus_prev']*2, ['G1', 'G2'], ['missing', 'vce1_prev'], 'bad']:
            with self.assertRaises(ValueError):
                validate_rails(self.env, pair, 4)
        with self.assertRaises(ValueError):
            validate_rails(self.env, self.kw['rails'], 0)
        del self.env['io_prev']
        with self.assertRaises(ValueError):
            validate_rails(self.env, self.kw['rails'], 4)
