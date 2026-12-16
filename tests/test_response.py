import unittest

import numpy as np

from portswitch_sr.physics import evaluate
from portswitch_sr.response import _directions, _linear, _pairs, response_x
from portswitch_sr.search import fit
from portswitch_sr.sweep import _validate_config


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.fit = np.arange(30) < 20
        self.valid = ~self.fit
        self.z = np.zeros(30)
        self.one = np.ones(30)
        self.y = np.zeros((30, 1), dtype=bool)
        self.env = dict(G1=self.z, G1_prev=self.z, vfvd=self.one)

    def run_test(self, **override):
        settings = dict(edge='off', loop='off', leakage='off', eps_i=.01,
                        rails=None, support=2, event_support=2, max_depth=40)
        settings.update(override)
        return response_x([0]*self.y.shape[1], self.env, self.y, self.z,
                          self.fit, self.valid, **settings)

    def test_reject_bad_options(self):
        for kw in (dict(x_response=1), dict(x_loop='yes'), dict(x_leakage=True),
                   dict(x_weak_decay=1)):
            with self.assertRaises(ValueError):
                fit(None, **kw)
            with self.assertRaises(ValueError):
                _validate_config(None, kw)

    def test_pairs_exclude_last_row_gap_and_group_boundaries(self):
        fit = np.array([True, True, False, True, True, True])
        groups = np.array([0, 0, 0, 0, 1, 1])
        pairs = _pairs(np.ones(6, dtype=bool), fit, groups)
        np.testing.assert_array_equal(pairs, [0, 4])

    def test_collinear_and_insufficient_responses_abstain(self):
        self.assertIsNone(_linear([self.one, self.one], self.z, np.arange(20), 3))
        self.assertIsNone(_linear([self.one], self.z, np.arange(2), 3))

    def test_response_uses_consecutive_fit_targets(self):
        rng = np.random.default_rng(762)
        port = np.tile([-2., 1., 2.], 10)
        # On negative port current an ideal undriven device conducts.
        volts = np.roll(np.maximum(0., port), 1)
        self.y[:, 0] = port < 0
        self.env.update(G2=self.one, G2_prev=self.z, vfvd=self.z, vce1_prev=volts,
                        io_prev=port, io_prev2=rng.normal(size=30),
                        A_prev=rng.normal(size=30), B_prev=rng.normal(size=30))
        opts = dict(edge='guarded', rails=['A_prev', 'B_prev'])
        rule, log = self.run_test(**opts)
        np.testing.assert_array_equal(evaluate(rule[0], self.env), self.y[:, 0])
        info = log[0][0]['tests'][0]
        np.testing.assert_allclose(info['coefficients'], [1, 0, 0, 0], atol=1e-12)
        self.assertEqual(info['pairs'], 12)
        volts[20:] = 123.
        self.assertEqual(self.run_test(**opts), (rule, log))
        self.y[-1, 0] = True
        self.assertEqual(self.run_test(**opts), ([0], [[]]))

    def test_multiple_ports_disable_edge(self):
        self.env.update(io1_prev=self.one, io1_prev2=self.z, io2_prev=self.one)
        self.assertEqual(self.run_test(edge='guarded', rails=['A_prev', 'B_prev']), ([0], [[]]))

    def test_conductance_support_and_depth(self):
        # OFF slope is 0.5, so negative current alone does not prove conduction.
        u = np.tile([2., -1., -2.], 10)
        self.env.update(vce1_prev=u, ice1_prev=u*.5, ice1_prev2=u*.5)
        self.y[:, 0] = u < -1
        rule, logs = self.run_test(leakage='both')
        self.assertEqual(logs[0][0]['tests'][0]['conductance'], .5)
        np.testing.assert_array_equal(evaluate(rule[0], self.env), self.y[:, 0])
        self.assertEqual(self.run_test(leakage='both', max_depth=2), ([0], [[]]))
        self.y[-1, 0] = False
        self.assertEqual(self.run_test(leakage='both'), ([0], [[]]))

    def test_one_class_requires_explicit_extrapolation(self):
        self.env.update(vce1_prev=self.one, ice1_prev=self.one, ice1_prev2=self.one)
        self.assertEqual(self.run_test(leakage='both'), ([0], [[]]))
        _, logs = self.run_test(leakage='physical')
        self.assertEqual(logs[0][0]['tests'][0]['fit_on'], 0)

    def test_loop_orientation_requires_both_polarities(self):
        p = np.tile([-1., 1.], 15)
        self.assertEqual(_directions(-p, p, p, self.fit, self.valid, .01, 2), 1)
        self.assertIsNone(_directions(p, p, p, self.fit, self.valid, .01, 2))
        self.assertIsNone(_directions(-p, p, p, self.fit, self.valid & (p > 0), .01, 2))

    def test_loop_identity_and_extrapolation(self):
        p = np.tile([-1., 1.], 15)
        self.y = np.column_stack((self.one, self.one, p > 0, p < 0)).astype(bool)
        self.env.update(G1=self.one, G2=self.one, G1_prev=self.one, G2_prev=self.one,
                        vce1_prev=self.one, vce2_prev=self.one, vfvd=self.z,
                        vce3_prev=1-2*p, vce4_prev=1+2*p, ice3_prev=-p, ice4_prev=p,
                        io_prev=p, io_prev2=p.copy())
        projected, audit = self.run_test(loop='project')
        supported, _ = self.run_test(loop='supported')
        self.assertEqual(audit[2][0]['tests'][0]['weak_fit'], 0)
        self.assertEqual(audit[3][0]['tests'][0]['orientation'], -1)
        sample = dict(self.env, io_prev=.001, io_prev2=-1.)
        self.assertEqual(evaluate(projected[2], sample)[1], 1)
        self.assertEqual(evaluate(supported[2], sample)[1], 0)
        self.env['vce3_prev'][-1] += .001
        self.assertFalse(any(self.run_test(loop='project')[1]))

    def test_weak_decay_honors_direction_and_validation(self):
        # Only even rows satisfy the context. The next increment is half the last.
        p = np.tile([2., 2.5], 15)
        older = np.tile([1., 2.5], 15)
        self.env.update(G2=self.one, G2_prev=self.one, vfvd=self.z,
                        io_prev=p, io_prev2=older, ice1_prev=-.001*self.one,
                        ice1_prev2=-.005*self.one, vce1_prev=-self.one,
                        vce1_prev2=-4*self.one)
        _, logs = self.run_test(weak=True)
        self.assertEqual(logs[0][0]['tests'][0]['factor'], .5)
        self.y[28, 0] = True
        self.assertFalse(any(self.run_test(weak=True)[1]))
        self.y[28, 0] = False
        p[1] = 1.
        self.assertFalse(any(self.run_test(weak=True)[1]))
