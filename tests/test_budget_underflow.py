"""Synthetic checks for weak-current recovery and fixed port-trial budgets."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from portswitch_sr import coupled
from portswitch_sr.modal import _columns, compile_trials, select_trials
from portswitch_sr.physics import Trace, evaluate, model_cost, predict
from portswitch_sr.search import fit
from portswitch_sr.sweep import _validate_config
from portswitch_sr.underflow import protect


class RecoverCurrent(unittest.TestCase):
    def setUp(self):
        self.g = 2.**-25
        u = np.linspace(.5, 1.5, 10)
        self.env = dict(vce1_prev=u, ice1_prev=u*self.g, vfvd=np.full(len(u), .125))
        self.train = np.arange(len(u)) < 7
        self.valid = ~self.train
        self.model = dict(format='portswitch-sr/1', inputs=list(self.env),
                          channels=['S1'], rules=[('pos', 'ice1_prev')])

    def recover(self, **options):
        args = dict(model=self.model, env=self.env, train=self.train, valid=self.valid,
                    eps=1e-6, support=4, mode='leakage')
        return protect(**dict(args, **options))

    def abstains(self, **options):
        result, audit = self.recover(**options)
        self.assertIs(result, self.model)
        self.assertEqual(audit['slopes'], {})

    def test_disabled_or_incomplete_calibration_keeps_original(self):
        self.abstains(mode='off')
        self.abstains(eps=0.)
        self.abstains(support=8)
        self.abstains(valid=np.zeros_like(self.valid))
        for missing in ('vfvd', 'vce1_prev'):
            self.abstains(env={k: v for k, v in self.env.items() if k != missing})

    def test_validation_can_reject_but_cannot_fit_conductance(self):
        self.train[4:] = False
        i = self.env['ice1_prev'].copy()
        i[self.valid] *= 1.00005
        i[self.train] *= np.array([.99995, .99995, 1.00005, 1.00005])
        _, audit = self.recover(env=dict(self.env, ice1_prev=i))
        self.assertAlmostEqual(audit['slopes']['ice1_prev']/self.g, 1., places=12)
        i[-1] *= 1.1
        self.abstains(env=dict(self.env, ice1_prev=i))
        self.abstains(env=dict(self.env, ice1_prev=-self.env['ice1_prev']))

    def test_existing_zero_in_fit_gap_or_validation_prevents_rewrite(self):
        self.train[6] = False
        for row in (2, 6, 9):
            with self.subTest(row=row):
                i = self.env['ice1_prev'].copy()
                i[row] = 0.
                self.abstains(env=dict(self.env, ice1_prev=i))

    def test_forward_drop_and_binary16_rounding_boundaries(self):
        model, _ = self.recover()
        u = [.25, np.nextafter(.25, 1.), .75, 1., np.nextafter(1., 2.), -.2]
        rows = [[v, 0., .125] for v in u]
        self.assertEqual(np.float16(self.g), 0.)
        np.testing.assert_array_equal(predict(model, rows)[:, 0], [0, 1, 1, 1, 0, 0])

    def test_nonzero_measurements_are_preserved_exactly(self):
        i = np.array([1e-12, -1e-12, 1e-3, -1e-3])
        env = dict(vce1_prev=np.full(4, .75), ice1_prev=i, vfvd=np.full(4, .125))
        for mode in ('leakage', 'midpoint'):
            model, _ = self.recover(mode=mode)
            np.testing.assert_array_equal(evaluate(model['bindings'][0][1], env), i)

    def test_leakage_and_midpoint_are_distinct_after_json_round_trip(self):
        self.model['rules'] = [('gt', 'ice1_prev', 2.**-26)]
        for mode, expected in [('leakage', 1), ('midpoint', 0)]:
            model, audit = self.recover(mode=mode)
            self.assertEqual(audit, dict(mode=mode, slopes={'ice1_prev': self.g}))
            restored = json.loads(json.dumps(model, allow_nan=False))
            self.assertEqual(predict(restored, [[.75, 0., .125]])[0, 0], expected)

    def test_alias_is_shared_and_does_not_shadow_existing_names(self):
        name = 'recovered_ice1_prev'
        original = dict(self.model, format='portswitch-sr/2', inputs=list(self.env)+[name+'_'],
                        bindings=[(name, ('abs', 'ice1_prev'))],
                        rules=[('and', ('pos', name), ('pos', 'ice1_prev'))])
        before = deepcopy(original)
        graph, _ = self.recover(model=original)
        self.assertEqual(original, before)
        self.assertEqual(len(graph['bindings']), 2)
        self.assertEqual(predict(graph, [[.75, 0., .125, 0.]])[0, 0], 1)

    def test_each_lag_uses_its_own_voltage_and_conductance(self):
        u = self.env['vce1_prev']
        env = dict(self.env, vce1_prev2=2*u, ice1_prev2=u*self.g, ice2_prev=u*self.g)
        original = dict(self.model, inputs=list(env), channels=['S1', 'S2', 'S3'],
                        rules=[('pos', key) for key in ('ice1_prev', 'ice1_prev2', 'ice2_prev')])
        graph, audit = self.recover(model=original, env=env)
        self.assertEqual(audit['slopes'], {'ice1_prev': self.g, 'ice1_prev2': self.g/2})
        rows = [[.2, 0., .125, 1.5, 0., 0.], [.75, 0., .125, .2, 0., 0.]]
        np.testing.assert_array_equal(predict(graph, rows), [[0, 1, 0], [1, 0, 0]])

    def test_fit_wraps_selected_graph_only_when_requested(self):
        env = dict(self.env, ice1_prev2=self.env['ice1_prev'], vce1_prev2=self.env['vce1_prev'])
        data = Trace(np.column_stack(list(env.values())), list(env), np.ones((10, 1)),
                     ['S1'], np.zeros(10))
        cfg = dict(iterations=0, steps=0, tune=False, parameters=dict(eps_i=1e-6),
                   x_coupled='four')
        selected = dict(self.model, inputs=data.names, stages=4)
        with patch('portswitch_sr.modal.select_trials',
                   side_effect=lambda base, *_: (dict(base, **selected), {'selected': 4})):
            plain, log = fit(data, **cfg)
            guarded, audit = fit(data, x_underflow='leakage', **cfg)
        self.assertNotIn('underflow', log)
        self.assertEqual(guarded['search']['x_underflow'], 'leakage')
        self.assertEqual(audit['underflow']['slopes'], {'ice1_prev': self.g})
        self.assertEqual(audit['coupled']['selected'], 4)
        rows = [[.75, 0., .125, 0., .75]]
        self.assertEqual(predict(plain, rows)[0, 0], 0)
        self.assertEqual(predict(guarded, rows)[0, 0], 1)

    def test_fit_and_sweep_reject_unsupported_options(self):
        for key, value in [('x_underflow', True), ('x_underflow', None),
                           ('x_underflow', 'guess'), ('x_coupled', 'five')]:
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(ValueError, key):
                    fit(None, **{key: value})
                with self.assertRaisesRegex(ValueError, key):
                    _validate_config(None, {key: value})


class FixedBudgets(unittest.TestCase):
    def setUp(self):
        # Two diagonal ports permit an independent elementwise voltage solve.
        rng = np.random.default_rng(291)
        shape = (512, 2)
        G, B = np.array([.01, .25, .75]), np.array([0., .24, -.74])
        h, R, dt, frequency = .02, .1, .001, 50.
        self.source = coupled.compile_model(dict(
            G=G, B=B, N=np.eye(2), Q=np.eye(2), bias=[0., 0.], plane=np.eye(2),
            J=[[0., -1.], [1., 0.]], h=h, R=R, dt=dt, frequency=frequency))
        g, gp = (rng.integers(2, size=shape) for _ in range(2))
        p = rng.integers(3, size=shape)
        v, i, v2 = (rng.normal(size=shape) for _ in range(3))
        vf = np.ones((len(p), 1))*.5
        i2 = G[p]*v2+B[p]*vf
        rows = dict(g=g, gp=gp, previous=p, v=v, i=i, v2=v2, i2=i2,
                    dc=0*vf, dc2=0*vf, vf=vf)
        self.X = np.column_stack([rows[k] for k, _ in _columns(2)])
        self.names = [key for _, keys in _columns(2) for key in keys]
        self.channels = ['S1', 'S2']

        def rotation(angle):
            c, s = np.cos(angle), np.sin(angle)
            return np.array([[c, -s], [s, c]])

        angle = 2*np.pi*frequency*dt
        F, H = rotation(angle), rotation(angle/2)
        q, qp = -i, -i2
        rhs = v+v2-R*(q+qp)-(q-qp)/h
        e = np.linalg.solve(np.eye(2)+F.T, rhs.T).T
        states = np.where(g != gp, 2*g, p)
        lo = -vf*np.where((g == gp) & (p == 1), .5, 1.)
        hi = vf*np.where((g == gp) & (p == 2), .5, 1.)
        self.expected = {}
        for depth in range(1, 7):
            d = 1/G[states]
            base = -d*B[states]*vf
            C = 1+h*(d+R)
            mid = (q+h*(base-e@H.T))/C
            end = (mid+h*(base-e@F.T))/C
            u = base-d*end
            self.expected[depth] = np.where(u < lo, 1, np.where(u > hi, 2*g, 0))
            states = np.where(u < -vf, 1, np.where(u > vf, 2*g, 0))

    def test_extended_depths_match_final_only_half_thresholds(self):
        cost = 0
        for depth in (4, 5, 6):
            with self.subTest(depth=depth):
                graph = compile_trials(self.source, self.names, self.channels, depth, 'half')
                self.assertEqual(graph['stages'], depth)
                self.assertGreater(model_cost(graph), cost)
                cost = model_cost(graph)
                np.testing.assert_array_equal(predict(graph, self.X), self.expected[depth])

    def select(self, mode, depth, bad_feedback=False):
        data = Trace(self.X, self.names, self.expected[depth], self.channels, np.zeros(len(self.X)))
        base = dict(search={'x_coupled': mode}, inputs=data.names, channels=data.channels, rules=[0, 0])
        feedback = data.y.copy()
        if bad_feedback:
            feedback[-1, 0] = int(feedback[-1, 0] == 0)
        with patch('portswitch_sr.modal._fit_ports', return_value=(self.source, {}, ~data.split(.2, 1))), \
                patch('portswitch_sr.modal.recursive_predictions', return_value=feedback):
            chosen, audit = select_trials(base, data, .2, mode, 'half')
        return base, chosen, audit

    def test_fixed_budget_compares_only_baseline_and_requested_depth(self):
        for mode, depth in [('four', 4), ('six', 6)]:
            with self.subTest(mode=mode):
                base, chosen, audit = self.select(mode, depth)
                self.assertEqual([t['stages'] for t in audit['trials']], [None, depth])
                self.assertNotIn('feedback', audit['trials'][0])
                self.assertEqual(audit['selected'], depth)
                self.assertEqual(chosen['search'], base['search'])

    def test_bad_validation_feedback_rejects_fixed_budget(self):
        base, chosen, audit = self.select('six', 6, bad_feedback=True)
        self.assertIs(chosen, base)
        self.assertIn('abstained', audit)
        self.assertEqual(audit['trials'][1]['feedback']['check_x'], 1)

    def test_default_search_keeps_short_budgets(self):
        _, _, audit = self.select('search', 2)
        self.assertEqual([t['stages'] for t in audit['trials']], [None, 1, 2, 3])
