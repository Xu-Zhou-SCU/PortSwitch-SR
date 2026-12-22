import unittest
import numpy as np

from portswitch_sr.envelope import _cuts, envelope_x
from portswitch_sr.physics import evaluate
from portswitch_sr.search import fit
from portswitch_sr.series import _root, series_veto
from portswitch_sr.sweep import _validate_config


class SeriesTests(unittest.TestCase):
    def setUp(self):
        # Interleave one simultaneous rise and its subsequent training observation.
        self.n = 48
        q = np.tile([1., -1.], 12)
        z = np.tile(np.linspace(1., 3., 8), 3)
        current = np.empty(self.n)
        current[::2], current[1::2] = q, q*.03*(z-2.)
        gate = np.tile([1., 0.], 24)
        v = np.zeros(self.n)
        v[::2] = q*z
        self.env = dict(io_prev=current, vfvd=np.zeros(self.n), G1=gate, G2=gate.copy(),
                        G1_prev=1-gate, G2_prev=1-gate, vce1_prev=v, vce2_prev=np.zeros(self.n),
                        ice1_prev=np.ones(self.n), ice2_prev=-np.ones(self.n))
        self.group = np.zeros(self.n, int)
        self.fit = np.arange(self.n) < 32
        self.y = np.ones((self.n, 2), bool)
        self.kw = dict(order=2, support=4, eps_i=.001, max_depth=24)

    def learn(self):
        return series_veto([1, 1], self.env, self.y, self.group, self.fit, ~self.fit, **self.kw)

    def test_joint_transition_and_static_boundaries(self):
        rules, edits = self.learn()
        self.assertEqual(edits[0], edits[1])
        record = edits[0][0]
        self.assertAlmostEqual(record['root'], 2.)
        self.assertEqual((record['fit_pairs'], record['validation_pairs']), (16, 8))
        # Evaluate a single step in isolation, with no following observation.
        env = {k: v[0] for k, v in self.env.items()}
        env.update(vce1_prev=2., vfvd=.1)
        for rule in rules:
            self.assertEqual(evaluate(rule, env), 0.)
            for name, value in [('G1', 0.), ('G2_prev', 1.), ('vfvd', 0.),
                                ('io_prev', .2), ('vce1_prev', 2.3)]:
                self.assertEqual(evaluate(rule, {**env, name: value}), 1.)
            self.assertEqual(evaluate(rule, dict(env, io_prev=-1., vce1_prev=-2.)), 0.)
            self.assertEqual(evaluate(rule, dict(env, vce1_prev=4., vfvd=4.)), 1.)

    def test_no_cross_group_target_or_unvalidated_pair(self):
        self.group[1::2] = 1
        self.assertEqual(self.learn(), ([1, 1], [[], []]))
        self.group[:] = 0
        self.fit[1::2] = False
        self.assertEqual(self.learn(), ([1, 1], [[], []]))

    def test_excluded_target_does_not_affect_fit(self):
        self.fit[9] = False
        before = self.learn()[1][0][0]
        self.env['io_prev'][9] = 1e6
        after = self.learn()[1][0][0]
        self.assertEqual(before, after)
        self.assertEqual(after['fit_pairs'], 15)

    def test_abstention_and_pair_level_veto(self):
        self.env['ice2_prev'][35] = 1.
        self.assertEqual(self.learn(), ([1, 1], [[], []]))
        self.env['ice2_prev'][35] = -1.
        self.env['vfvd'][34] = 1.
        self.assertEqual(self.learn(), ([1, 1], [[], []]))
        self.env['vfvd'][34] = 0.
        self.kw['max_depth'] = 5
        self.assertEqual(self.learn(), ([1, 1], [[], []]))
        self.kw['max_depth'] = 24
        self.env['io2_prev'] = self.env['io_prev']
        self.assertEqual(self.learn(), ([1, 1], [[], []]))

    def test_multiple_roots_and_poor_support(self):
        q = np.tile([1., -1.], 10)
        z = np.linspace(-2., 2., len(q))
        self.assertIsNone(_root(q, q*z, q*(z*z-1), 2, 2))
        self.assertIsNone(_root(q, 2*q, q*z, 1, 2))
        self.assertIsNone(_root(q, q*z, q*(z-1.9), 1, 2))


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.io = np.tile([1., -1.], 8)
        self.env = dict(G1=np.ones(16), G1_prev=np.ones(16),
                        io_prev=self.io.copy(), io_prev2=self.io.copy(),
                        ice2_prev=-np.ones(16), vce2_prev=-self.io.copy())
        self.train = np.arange(16) < 12
        self.y = self.io > 0

    def learn(self, mode, expr=0, rails=None):
        return envelope_x(expr, 2, self.env, self.y, self.train, ~self.train, mode=mode,
                          span=1, support=3, rails=rails, eps_i=.1, max_depth=30)

    def test_hold_preserves_disagreement(self):
        add, log = self.learn('hold')
        veto, _ = self.learn('hold', 1)
        self.assertEqual(log[0]['votes'], 9)
        np.testing.assert_array_equal(evaluate(add, self.env), self.y)
        np.testing.assert_array_equal(evaluate(veto, self.env), self.y)
        self.env['io_prev2'][0] = 8.
        self.assertEqual(evaluate(add, self.env)[0], 0)
        self.assertEqual(evaluate(veto, self.env)[0], 1)

    def test_extremes_keep_both_votes_on_unseen_disagreement(self):
        for prior in (0, 1):
            base, _ = self.learn('both', prior)
            trial, history = self.learn('extremes', prior)
            self.assertEqual(history[0]['original_votes'], 9)
            self.assertEqual(history[0]['supports'], 1)
            self.assertEqual(history[0]['votes'], 2)
            for delta in (-8., -1., 0., 1., 8.):
                env = dict(self.env, io_prev2=self.io - delta)
                np.testing.assert_array_equal(evaluate(base, env), evaluate(trial, env))

    def test_support_and_orientation_are_separate(self):
        from portswitch_sr.envelope import _endpoints
        anchors = [(1, 0), (1, 0), (1, 0), (1, 2), (-1, 0), (-1, 0), (-1, 0)]
        self.assertEqual(_endpoints(range(7), anchors), [0, 2, 3, 4, 6])
        self.assertEqual(_endpoints([], []), [])

    def test_interior_support_is_kept(self):
        # Thresholds from three distinct ON supports have two bends.
        self.env['io_prev'] = np.tile([2., -5., 1.5, -5., 2., -5., 2., -5.], 2)
        d = np.tile([1., 0., 0., 0., -1., 0., 1., 0.], 2)
        self.env['io_prev2'] = self.env['io_prev'] - d
        rule, log = self.learn('extremes')
        self.assertEqual(log[0]['supports'], 3)
        self.assertLess(log[0]['votes'], log[0]['original_votes'])
        env = dict(self.env, io_prev=np.full(16, 1.25), io_prev2=np.full(16, 1.25))
        np.testing.assert_array_equal(evaluate(rule, env), np.zeros(16))

    def test_edge_adds_only_on_unanimity(self):
        self.env.update(G1_prev=np.zeros(16), ice2_prev=np.zeros(16),
                        u1_prev=np.ones(16), u2_prev=np.ones(16))
        rails = ('u1_prev', 'u2_prev')
        rule, _ = self.learn('edge', rails=rails)
        keep, _ = self.learn('edge', 1, rails)
        np.testing.assert_array_equal(evaluate(rule, self.env), self.y)
        np.testing.assert_array_equal(evaluate(keep, self.env), np.ones(16))
        self.env['u1_prev'][0] = 2.
        self.assertEqual(evaluate(rule, self.env)[0], 0.)
        self.assertEqual(self.learn('edge'), (0, []))

    def test_validation_mistake_rejects_cuts(self):
        self.y[-1] = True
        self.assertEqual(_cuts(self.env, 'io_prev', 'io_prev2', np.ones(16, bool), self.y,
                               self.train, ~self.train, 1, 3, False), [])

    def test_reject_invalid_modes_before_search(self):
        for cfg in (dict(x_series_order=True), dict(x_series_order=3),
                    dict(x_event_support=1), dict(x_envelope='not-a-mode')):
            with self.assertRaises(ValueError):
                fit(None, **cfg)
            with self.assertRaises(ValueError):
                _validate_config(None, cfg)
