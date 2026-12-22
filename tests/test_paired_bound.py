from fractions import Fraction
from itertools import product
import json
from types import SimpleNamespace
import unittest

import numpy as np

from examples.paired_bound import (apply_bound, bounded_holds, bounded_model,
                                   difference_limit, fit_bound)
from examples.paired_current import holds
from portswitch_sr.physics import predict


class PairedBoundTests(unittest.TestCase):
    def setUp(self):
        self.names = ['a', 'b', 's1_prev', 's2_prev', 's3_prev', 's4_prev',
                      'ice1_prev', 'ice2_prev', 'vce3_prev', 'vce4_prev', 'G3', 'G4']
        self.model = dict(inputs=self.names, channels=['S1', 'S2', 'S3', 'S4'],
                          rules=['a', 'b', 2., 1.])
        self.rule = dict(gain=1., limit=.25, bound=1.,
                         threshold=difference_limit(1., .25, 1.),
                         roles=[dict(target=j, plus=2, minus=3) for j in (0, 1)])
        self.rules = [self.rule]
        self.row = [0., 0., 1., 1., 0., 0., -0., 0., 0., .5, 0., 0.]

    def test_fit_both_directions_and_one_shared_open_range(self):
        rng = np.random.default_rng(271)
        n = 80
        cols = {}
        for lag in ('_prev', '_prev2'):
            a, b, c, d, e = rng.uniform(.05, .2, (5, n))
            b += .25
            c += .25
            c[1] = .5
            volts = [a, b, c, d, e, b+c-e]
            currents = [x * 2.**-25 for x in (a, b, c, d, a-b, d-c)]
            for j, (v, i) in enumerate(zip(volts, currents), 1):
                cols[f'vce{j}'+lag] = v
                cols[f'ice{j}'+lag] = i
            cols['Udcp1'+lag] = a + e
            cols['Udcn1'+lag] = d + b + c - e
            cols['io'+lag] = currents[1] - currents[2]
        for j in range(1, 7):
            cols[f's{j}_prev'] = np.zeros(n)
            if j < 5:
                cols[f'G{j}'] = np.zeros(n)
        cols['s5_prev'][::2] = 1.
        cols['s6_prev'][1::2] = 1.
        y = np.zeros((n, 6), dtype=np.int8)
        y[::4, 4] = y[1::4, 5] = 1
        trace = SimpleNamespace(names=list(cols), X=np.column_stack(list(cols.values())),
                                y=y, group=np.zeros(n, dtype=int),
                                channels=[f'S{j}' for j in range(1, 7)])
        specs = [dict(channels=[4, 3, 2, 1, 6, 5], reverse=['io'],
                      ports={'Udcp1': 'Udcn1', 'Udcn1': 'Udcp1'})]
        self.assertFalse(fit_bound(trace, []))
        fitted, = json.loads(json.dumps(fit_bound(trace, specs)))
        self.assertEqual(fitted['bound'], 1.)
        self.assertEqual(fitted['gain'], 2.**-25)
        self.assertEqual([e['target'] for e in fitted['roles']], [4, 5])
        y[0, 5] = 1
        self.assertFalse(fit_bound(trace, specs))

    def test_strict_bound_and_either_polarity(self):
        q = self.rule['threshold']
        self.assertEqual(q, .25 + 1./2048)
        above = float(np.nextafter(np.float16(q), np.float16(1.)))
        x = np.tile(self.row, (8, 1))
        x[:, 8:10] = [[0, q], [0, above], [-above, 0], [-1, 0], [0, 1],
                      [-.5, -.125], [.5, 0], [-65504, 65504]]
        ok = bounded_holds(self.names, x.astype('f2'), 4, self.rules)
        np.testing.assert_array_equal(np.flatnonzero(ok[:, 0]), [1, 2, 5])
        self.assertFalse(ok[:, 1:].any())
        self.assertFalse((ok & ~holds(self.names, x, 4, self.rules)).any())

    def test_signed_zero_state_history_veto_and_current_paths(self):
        z = [-2.**-24, -0., 0., 2.**-24]
        x = np.array(list(product(*([range(3)]*6), z, z, [0.], [.5], [0.], [0.])))
        base = predict(self.model, x)
        fixed, rejected = apply_bound(self.names, x, base, self.rules)
        graph = bounded_model(self.model, self.rules)
        np.testing.assert_array_equal(predict(graph, x), fixed)
        np.testing.assert_array_equal(fixed[base > 0], base[base > 0])
        self.assertTrue(rejected.any())
        self.assertTrue((fixed != base).any())
        self.assertFalse(((fixed != base) & (fixed[:, :2] > 0).all(axis=1)[:, None]).any())
        self.assertEqual(self.model['rules'], ['a', 'b', 2., 1.])
        mirror = x[:, [1, 0, 3, 2, 4, 5, 7, 6, 8, 9, 10, 11]]
        np.testing.assert_array_equal(predict(graph, mirror), fixed[:, [1, 0, 2, 3]])

    def test_half_cell_bound_and_rounded_equality(self):
        codes = np.arange(65536, dtype='u2').view('f2')
        v = codes[np.isfinite(codes)].astype(float)
        x = np.tile(self.row, (len(v), 1))
        x[:, 8] = v
        x[:, 9] = v[::-1]
        for bound in (2.**-13, .5, 65536.):
            rule = dict(self.rule, bound=bound, threshold=difference_limit(1., .25, bound))
            actual = bounded_holds(self.names, x, 4, [rule])
            reference = holds(self.names, x, 4, [rule])
            self.assertFalse((actual & ~reference).any())
        for gain in (1.e-310, 2.e-6, 1., 9.):
            for limit in (0., gain*.25 - 3.e-12, 1.):
                if limit < 0:
                    continue
                q = difference_limit(gain, limit, 1.)
                if q < 131008.:
                    d = q + 2.**-24 - 1./2048
                    self.assertGreater(gain*d - 3.e-12, limit)
                    self.assertGreater(Fraction(gain)*Fraction(d)-Fraction(3.e-12), limit)

    def test_reject_invalid_inputs_and_mismatched_rules(self):
        for gain, limit, b in [(0., 0., 1.), (1., -1., 1.), (np.inf, 0., 1.),
                                (1., np.nan, 1.), (1., 0., .3), (1., 0., 2.**-14)]:
            with self.assertRaises(ValueError):
                difference_limit(gain, limit, b)
        for idx, value in [(8, .1), (9, np.inf), (6, -1.e-10), (2, -1.)]:
            x = np.array([self.row])
            x[0, idx] = value
            with self.assertRaises(ValueError):
                bounded_holds(self.names, x, 4, self.rules)
        for rules in [self.rules*2, [dict(self.rule, threshold=0.)]]:
            with self.assertRaises(ValueError):
                bounded_model(self.model, rules)
        with self.assertRaises(ValueError):
            bounded_model(dict(self.model, inputs=self.names + ['G1']), self.rules)
        with self.assertRaises(ValueError):
            apply_bound(self.names, [self.row], [[-1, 0, 0, 0]], self.rules)
