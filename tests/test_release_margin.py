from types import SimpleNamespace
import unittest

import numpy as np

from examples.pair_support import fit_pair_locks, protect
from examples.release_margin import _drive, fit_margin, continuations


class ReleaseMarginTests(unittest.TestCase):
    def setUp(self):
        self.orders = [[2, 1]]
        self.names = ['vfvd'] + [field.format(j) for j in (1, 2) for field in
                                 ('ice{}_prev', 'vce{}_prev', 'vce{}_prev2', 's{}_prev')]
        self.x = np.tile([0., -1e-8, -1e-6, -2e-6, 1.] + [-1e-8, -1e-6, -2e-6, 1.], (4, 1))
        self.t = SimpleNamespace(X=self.x, names=self.names, channels=['S1', 'S2'],
                                 group=np.array([0, 0, 0, 1]),
                                 y=np.array([[0, 0], [0, 1], [1, 0], [1, 1]]))

    def test_pair_uses_only_actual_support(self):
        pairs = fit_pair_locks(self.t, [0], self.orders)
        self.assertEqual(pairs, {(0, 1): [1, 1, 1, 0]})
        self.assertFalse(fit_pair_locks(self.t, [0, 1], self.orders))
        self.assertFalse(fit_pair_locks(self.t, [1], self.orders))
        with self.assertRaises(ValueError):
            fit_pair_locks(self.t, [0, 2], self.orders)
        self.t.names = self.names + ['G2']
        self.assertFalse(fit_pair_locks(self.t, [0], self.orders))
        self.assertFalse(fit_margin(self.t, self.orders))

    def test_pair_does_not_rewrite_old_states_or_path(self):
        pairs = fit_pair_locks(self.t, [0], self.orders)
        before = self.t.y
        trial = np.ones_like(before)
        trial[-1, 0] = 2
        out, rejected = protect(before, trial, pairs)
        np.testing.assert_array_equal(out, [[0, 0], [0, 1], [1, 0], [2, 1]])
        np.testing.assert_array_equal(rejected, before == 0)
        swapped, _ = protect(before[:, ::-1], trial[:, ::-1], pairs)
        np.testing.assert_array_equal(swapped[:, ::-1], out)
        with self.assertRaises(ValueError):
            protect(before, trial[1:], pairs)

    def test_both_members_must_supply_off_examples(self):
        self.t.y[:, 0] = 1
        self.assertIsNone(fit_margin(self.t, self.orders)[0]['limit'])
        self.t.y[:, 0] = 0
        self.assertIsNone(fit_margin(self.t, self.orders, both_on=True)[0]['limit'])
        self.assertAlmostEqual(fit_margin(self.t, self.orders)[0]['limit'], 1e-6)

    def test_uncertain_cells_and_positive_zero_abstain(self):
        params = fit_margin(self.t, self.orders)
        x = self.x.astype('f2').astype(float)
        x[0, 2] = -np.float16(1.5e-6)
        x[1, 2] = x[0, 2]
        x[1, 1] = 0.
        x[2, 2] = x[0, 2]
        x[2, 3] = x[0, 2]
        ok = continuations(self.names, x, 2, params)
        self.assertEqual(np.argwhere(ok).tolist(), [[0, 0]])
        x[0, 4] = 0
        self.assertFalse(continuations(self.names, x, 2, params).any())

    def test_rounding_cells_contain_signed_samples(self):
        v = np.array([65519., -65519., -1e-8, 1e-8, -0., 0., -1.e-4])
        z = np.full(v.shape, 1.e-6)
        lo, hi = _drive(v.astype('f2').astype(float), z, True)
        self.assertTrue(((lo <= -(v+z)) & (hi >= -(v+z))).all())
        self.assertEqual(lo[4], -z[4])
        self.assertEqual(hi[5], -z[5])
        with self.assertRaises(ValueError):
            _drive(v, z, True)

    def test_learned_balance_uses_current_orientation(self):
        from examples.paired_current import neighbours
        info = {'C': [[-1, 1, 1]], 'L': [[0]]}
        self.assertEqual(neighbours(info, ['G1', 'G2'], 2), (0, 1))
        self.assertIsNone(neighbours(info, ['G1'], 2))
        info['L'][0][0] = 1
        self.assertIsNone(neighbours(info, ['G1', 'G2'], 2))

    def test_midpoint_graph_respects_simultaneous_veto(self):
        from examples.paired_current import holds, midpoint_model
        from portswitch_sr.physics import predict
        names = self.names + ['G3', 'G4', 'vce3_prev', 'vce4_prev', 's3_prev', 's4_prev']
        rules = [dict(gain=1., limit=.5, roles=[dict(target=i, plus=2, minus=3)
                                                for i in (0, 1)])]
        model = dict(inputs=names, channels=['S1', 'S2', 'S3', 'S4'], rules=[0., 0., 2., 1.])
        x = np.column_stack((self.x.astype('f2').astype(float),
                             np.tile([0., 0., 1., 2., 0., 0.], (4, 1))))
        x[1, 1] = 0.
        x[2, 5] = 0.
        x[3, -2] = 1.
        proposed = holds(names, x, 4, rules, margin=False)
        p = predict(model, x)
        expected, _ = protect(p, np.where(proposed, 1, p), {(0, 1): [1, 1, 1, 0]})
        trial = midpoint_model(model, rules)
        np.testing.assert_array_equal(predict(trial, x), expected)
        np.testing.assert_array_equal(predict(midpoint_model(model, rules, fold=True), x), expected)
        np.testing.assert_array_equal(expected[:, :2], [[0, 0], [0, 1], [1, 0], [0, 0]])
        self.assertEqual(model['rules'], [0., 0., 2., 1.])
        with self.assertRaises(ValueError):
            midpoint_model(model, rules*2)

    def test_difference_threshold_includes_rounded_equality(self):
        from examples.paired_current import delta_limit
        unit = 2.**-24
        for gain in (1., 2e-6, 3.11, 1.e-310):
            for d in (0., unit, .25, 65504., 131008.):
                limit = d * gain
                for t in (limit, np.nextafter(limit, np.inf)):
                    bound = delta_limit(gain, t)
                    self.assertLessEqual(bound * gain, t)
                    if bound < 131008.:
                        self.assertGreater((bound + unit) * gain, t)
        for gain, limit in [(0., 1.), (-1., 0.), (1., -1.), (1., np.nan), (np.inf, 0.)]:
            with self.assertRaises(ValueError):
                delta_limit(gain, limit)

    def test_folded_pair_matches_on_state_and_signed_zero_grid(self):
        from itertools import product
        from examples.paired_current import midpoint_model
        from portswitch_sr.physics import predict
        names = ['a', 'b', 's1_prev', 's2_prev', 's3_prev', 's4_prev', 'ice1_prev',
                 'ice2_prev', 'vce3_prev', 'vce4_prev', 'G3', 'G4']
        model = dict(inputs=names, channels=['S1', 'S2', 'S3', 'S4'], rules=['a', 'b', 1., 2.])
        rules = [dict(gain=1., limit=.5, roles=[dict(target=i, plus=2, minus=3)
                                                  for i in (0, 1)])]
        i = [-2.**-24, -0., 0., 2.**-24]
        v = [-65504., -.5, 0., 2.**-24, .5, 65504.]
        x = np.array(list(product(*([range(2)]*4), range(3), range(3), i, i, v, v, [0], [0])))
        np.testing.assert_array_equal(predict(midpoint_model(model, rules), x),
                                      predict(midpoint_model(model, rules, fold=True), x))
