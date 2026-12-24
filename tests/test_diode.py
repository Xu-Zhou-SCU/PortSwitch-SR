import unittest
import numpy as np

from portswitch_sr.diode import current_crossing, diode_hold
from portswitch_sr.drive import drive_scale
from portswitch_sr.physics import evaluate
from portswitch_sr.search import fit
from portswitch_sr.sweep import _validate_config


class DiodeTests(unittest.TestCase):
    def setUp(self):
        self.fit = np.arange(8) < 6
        self.y = np.tile([False, True], 4)
        self.env = dict(G1=np.ones(8), G1_prev=np.ones(8), vfvd=np.full(8, 1.),
                        vce2_prev=np.where(self.y, -1.4, -1.1), io_prev=np.ones(8),
                        ice2_prev=np.where(self.y, -.08, -.02))
        self.kw = dict(support=2, eps_i=.1, max_depth=32)

    def learn(self, mode='guarded', base=0):
        return diode_hold(base, 2, self.env, self.y, self.fit, ~self.fit, mode=mode,
                          eps_u=0., **self.kw)

    def test_second_cut_uses_only_fit_rows(self):
        self.env['ice2_prev'][-1] = -.04
        self.assertEqual(self.learn('current'), (0, []))
        rule, audit = self.learn()
        self.assertEqual(audit[0]['cut_method'], 'off_limit')
        self.assertEqual(audit[0]['predicate'][-1], .02)
        np.testing.assert_array_equal(evaluate(rule, self.env), self.y)
        self.env['ice2_prev'][-2] = -.03
        self.assertEqual(self.learn(), (0, []))
        rule, _ = self.learn('overdrive')
        np.testing.assert_array_equal(evaluate(rule, self.env), self.y)

    def test_one_class_add_only(self):
        self.y[:] = True
        rule, audit = self.learn(base=1)
        self.assertEqual(audit[0]['action'], 'add')
        self.env['ice2_prev'][:] = 0.
        np.testing.assert_array_equal(evaluate(rule, self.env), np.ones(8))
        self.y[0] = False
        self.assertEqual(self.learn(), (0, []))

    def test_reject_outside_domain(self):
        e = self.env
        e['G2'] = np.zeros(8)
        e['G2_prev'] = np.zeros(8)
        rule, _ = self.learn()
        e['G1_prev'][1] = 0.
        e['G2'][3] = e['G2_prev'][3] = 1.
        e['io_prev'][5] = -.1
        e['vce2_prev'][7] = -1.
        np.testing.assert_array_equal(evaluate(rule, e), np.zeros(8))
        del e['G1_prev']
        self.assertEqual(self.learn(), (0, []))

    def cross(self, base=0):
        return current_crossing(base, 2, self.env, self.y, self.fit, ~self.fit, **self.kw)

    def setup_cross(self):
        self.env['io_prev'] = np.where(self.y, -1., 1.)
        self.env['io_prev2'] = self.env['io_prev'] * 3
        self.env['ice2_prev'] = -self.env['io_prev']

    def test_crossing_and_protection(self):
        self.setup_cross()
        rule, audit = self.cross()
        self.assertEqual(audit[0]['orientations'][0]['sign'], 1)
        np.testing.assert_array_equal(evaluate(rule, self.env), self.y)
        veto, _ = self.cross(1)
        np.testing.assert_array_equal(evaluate(veto, self.env), self.y)
        self.y[-1] = False
        self.assertEqual(self.cross(), (0, []))
        self.y[-1] = True
        self.env['ice2_prev'][0] = 0.
        self.assertEqual(self.cross(), (0, []))

    def test_conflicts_and_missing_history_keep_base(self):
        self.setup_cross()
        self.env['io2_prev'] = self.env['io_prev'].copy()
        self.env['io2_prev2'] = self.env['io_prev2'].copy()
        rules = [self.cross(b)[0] for b in (0, 1)]
        self.env['io2_prev'] *= -1
        self.env['io2_prev2'] *= -1
        for b, rule in enumerate(rules):
            np.testing.assert_array_equal(evaluate(rule, self.env), np.full(8, b))
        del self.env['io_prev2'], self.env['io2_prev2']
        self.assertEqual(self.cross(), (0, []))

    def test_no_fit_gain_rejects_crossing(self):
        self.setup_cross()
        self.kw['policy'] = 'observed'
        # Only the two validation rows could benefit.
        self.env['io_prev2'][:6] = self.env['io_prev'][:6]
        prior = ('pos', 'G1')
        self.y[:6] = True
        self.assertEqual(self.cross(prior), (prior, []))
        self.kw['policy'] = 'default'
        self.assertGreater(self.cross(prior)[1][0]['validation_gain'], 0)

    def test_fit_gain_and_local_continuity(self):
        self.setup_cross()
        self.kw['policy'] = 'observed'
        self.assertEqual(self.cross()[1][0]['fit_gain'], 3)
        self.kw['policy'] = 'steady'
        self.assertEqual(self.cross(), (0, []))
        self.env['ice2_prev2'] = self.env['ice2_prev'].copy()
        self.env['ice2_prev2'][1] *= -1.
        rule, edits = self.cross()
        self.assertEqual(edits[0]['fit_gain'], 2)
        expected = self.y.copy()
        expected[1] = False
        np.testing.assert_array_equal(evaluate(rule, self.env), expected)

    def test_crossing_modes_require_enabled_operator(self):
        for bad in [dict(crossing_policy='observed'), dict(crossing_policy='steady'),
                    dict(x_crossing=True, crossing_policy='unknown')]:
            with self.assertRaises(ValueError):
                fit(None, **bad)
            with self.assertRaises(ValueError):
                _validate_config(None, bad)

    def test_config(self):
        for bad in [dict(x_crossing=1), dict(x_diode='unknown'), dict(x_drive='unknown')]:
            with self.assertRaises(ValueError):
                fit(None, **bad)
            with self.assertRaises(ValueError):
                _validate_config(None, bad)


class DriveTests(unittest.TestCase):
    def setUp(self):
        self.train = np.arange(10) < 8
        self.env = dict(G1=np.ones(10), G1_prev=np.ones(10), io_prev=np.ones(10),
                        vfvd=np.ones(10), vce1_prev=np.array([3., 3., 3., 3.] + [1.]*6),
                        ice1_prev=np.array([1.]*4 + [.1]*6), ice1_prev2=np.full(10, -.5))
        self.y = np.ones(10, bool)

    def learn(self, mode='trend', support=3):
        return drive_scale(0, 1, self.env, self.y, self.train, ~self.train, mode=mode,
                           support=support, eps_i=.1, eps_u=0., max_depth=32)

    def test_drive_estimate(self):
        self.assertEqual(self.learn('level'), (0, []))
        rule, edits = self.learn()
        self.assertEqual(edits[0]['slope'], 2.)
        self.assertEqual(edits[0]['slope_labels'], 4)
        self.assertEqual(edits[0]['fit_gain'], 4)
        e = self.env
        e['G1'][4] = 0.
        e['io_prev'][5] = .1
        e['ice1_prev2'][6] = -.2
        np.testing.assert_array_equal(evaluate(rule, e), [0]*7 + [1]*3)

    def test_validation_veto_support_and_depth(self):
        self.y[-1] = False
        self.assertEqual(self.learn(), (0, []))
        self.y[-1] = True
        self.env['G1'][4] = self.env['G1'][5] = 0.
        self.assertEqual(self.learn('supported'), (0, []))
        self.assertTrue(self.learn()[1])
        self.assertEqual(self.learn(support=5), (0, []))
        del self.env['ice1_prev2']
        self.assertEqual(self.learn(), (0, []))
