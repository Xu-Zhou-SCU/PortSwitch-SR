import unittest

import numpy as np

from portswitch_sr.commutation import _interval, commutation_x
from portswitch_sr.physics import evaluate
from portswitch_sr.search import fit
from portswitch_sr.sweep import _validate_config


class CommutationTests(unittest.TestCase):
    def setUp(self):
        self.train = np.arange(12) < 8
        self.ones = np.ones(12)
        self.zeros = np.zeros(12)
        self.env = dict(G1=self.ones, G1_prev=self.ones, G2=self.zeros, G2_prev=self.zeros,
                        io_prev=self.ones, io_prev2=self.ones, vfvd=self.zeros)
        self.y = np.column_stack((self.ones, self.zeros)).astype(bool)

    def run_test(self, base=(1, 0), **settings):
        cfg = dict(band='off', decay='off', boundary=False, rails=None, support=2,
                   eps_i=1e-6, max_depth=36)
        cfg.update(settings)
        return commutation_x(base, self.env, self.y, self.train, ~self.train, **cfg)

    def test_exact_support_and_validation(self):
        current = np.array([1., 2., 3., 3., 5., 6., 7., 8., 1., 3., 4., 7.])
        y = (current > 2) & (current < 6)
        band = _interval(current, self.ones, y, self.train, ~self.train, 2)
        self.assertEqual((band['lower'], band['upper']), (2.5, 5.5))
        for change in (0, 2, 8):
            bad = y.copy()
            bad[change] = ~bad[change]
            self.assertIsNone(_interval(current, self.ones, bad, self.train, ~self.train, 2))
        self.assertIsNone(_interval(current, self.ones, y, self.train, ~self.train, 3))
        self.assertIsNone(_interval(current, self.ones, y, self.train, ~self.train & y, 2))

    def test_falling_edge_and_drop(self):
        current = np.array([1., 2., 3., 3., 5., 6., 7., 8., 1., 3., 4., 7.])
        self.env.update(G2_prev=self.ones, io_prev=current, vfvd=self.ones, link_prev=2*self.ones)
        self.y[:, 1] = (current > 2) & (current < 6)
        rules, logs = self.run_test(band='drop', rails=['link_prev'])
        self.assertEqual(logs[1][0]['kind'], 'band')
        self.assertEqual(logs[1][0]['fit_gain'], 3)
        np.testing.assert_array_equal(evaluate(rules[1], self.env), self.y[:, 1])
        one = {k: v[2] for k, v in self.env.items()}
        self.assertTrue(evaluate(rules[1], one))
        for field, value in [('io_prev', 2.5), ('io_prev', 5.5), ('vfvd', 0.),
                             ('vfvd', 2.), ('G2_prev', 0.), ('G1', 0.)]:
            self.assertFalse(evaluate(rules[1], {**one, field: value}))
        self.env['io2_prev'] = self.ones
        self.assertEqual(self.run_test(band='drop', rails=['link_prev'])[1], [[], []])

    def decay_data(self):
        # Both measurements approach zero from the negative side.
        i = np.tile([-1.5, -.9, -.6, -.2], 3)
        self.env.update(ice2_prev=i, ice2_prev2=i-1., vce2_prev=2*i-.2,
                        vce2_prev2=2*(i-1.)-.2, vfvd=.2*self.ones)
        self.y[:, 1] = i < -.8

    def test_recovery_vote_and_disagreement(self):
        self.decay_data()
        for mode, target in [('harmonic', .16), ('geometric', .2),
                             ('arithmetic', .25), ('agreement', .16)]:
            rules, logs = self.run_test(decay=mode)
            self.assertAlmostEqual(logs[1][0]['threshold'], target)
            np.testing.assert_array_equal(evaluate(rules[1], self.env), self.y[:, 1])
        self.assertAlmostEqual(logs[1][0]['voltage_test']['threshold'], .16)
        env = {k: v[1] for k, v in self.env.items()}
        env.update(vce2_prev=-.6, vce2_prev2=-2.6)
        for base in [0, 1]:
            r, _ = self.run_test((1, base), decay='agreement')
            self.assertEqual(evaluate(r[1], env), base)

    def test_insufficient_or_inconsistent_recovery_abstains(self):
        self.decay_data()
        self.assertEqual(self.run_test(decay='agreement', support=5)[1], [[], []])
        self.y[-1, 1] = True
        self.assertEqual(self.run_test(decay='geometric')[1], [[], []])
        self.y[-1, 1] = False
        self.env.pop('vce2_prev2')
        self.assertEqual(self.run_test(decay='agreement')[1], [[], []])
        self.assertTrue(self.run_test(decay='harmonic')[1][1])

    def test_ideal_limit_and_no_support(self):
        self.env['vfvd'] = self.ones
        rules, logs = self.run_test((0, 0), boundary=True)
        self.assertEqual(logs[0][0]['fit_labels'], 0)
        self.assertFalse(np.any(evaluate(rules[0], self.env)))
        self.assertTrue(np.all(evaluate(rules[0], dict(self.env, vfvd=self.zeros))))
        self.env['vfvd'] = self.zeros
        self.y[-1, 0] = False
        self.assertEqual(self.run_test((0, 0), boundary=True)[0], [0, 0])

    def test_stable_blocking_requires_consistent_port_sign(self):
        self.env.update(ice2_prev=self.ones, ice2_prev2=self.ones,
                        vce2_prev=self.ones, vce2_prev2=self.ones)
        rules, logs = self.run_test((1, 1), boundary=True)
        self.assertEqual(logs[1][0]['kind'], 'reverse_blocked')
        self.assertFalse(np.any(evaluate(rules[1], self.env)))
        self.assertTrue(np.all(evaluate(rules[1], dict(self.env, io_prev2=3*self.ones))))

    def test_reverse_hold_and_idle_edge(self):
        self.env.update(ice2_prev=-self.ones, ice2_prev2=-self.ones,
                        vce2_prev=-self.ones, vce2_prev2=-self.ones)
        self.y[:, 1] = True
        r, logs = self.run_test(boundary=True)
        self.assertEqual(logs[1][0]['kind'], 'reverse_hold')
        self.assertTrue(np.all(evaluate(r[1], self.env)))
        self.env.update(G2_prev=self.ones, io_prev=self.zeros, ice2_prev=self.zeros,
                        vce2_prev=self.ones)
        self.y[:, 1] = False
        r, logs = self.run_test((1, 1), boundary=True)
        self.assertEqual(logs[1][0]['kind'], 'idle_edge')
        self.assertFalse(np.any(evaluate(r[1], self.env)))

    def test_missing_history_or_limited_depth(self):
        self.assertEqual(self.run_test(boundary=True, max_depth=2)[1], [[], []])
        self.env.pop('G1_prev')
        self.assertEqual(self.run_test(boundary=True, decay='agreement')[1], [[], []])

    def test_invalid_plans(self):
        for cfg in [dict(x_band='other'), dict(x_decay=True), dict(x_boundary=1)]:
            with self.assertRaises(ValueError):
                _validate_config(None, cfg)
            with self.assertRaises(ValueError):
                fit(None, **cfg)
