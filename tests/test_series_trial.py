import unittest

import numpy as np

from portswitch_sr.physics import evaluate
from portswitch_sr.series_trial import series_trials


class SeriesTrialTests(unittest.TestCase):
    def setUp(self):
        self.index = np.arange(40)
        self.train = self.index < 20
        self.valid = (self.index >= 20) & (self.index < 30)
        self.group = (self.index >= 30).astype(int)
        self.rails = ['plus_prev', 'minus_prev']
        self.eps = .01
        self.build()

    def build(self, ideal=False):
        # Unsupported rows are excluded from both stages of identification.
        # Manufacture a different driver/diode resistance ratio than the examples.
        n = len(self.index)
        one = np.ones(n)
        vf = .25 * one
        if ideal:
            vf[self.train | self.valid] = 0.
        pulse = self.index % 5 != 0
        error = np.array([0., .5, -.5, 1., 0.])[self.index % 5]
        rng = np.random.default_rng(331)
        e = {f'{key}{j}_prev': rng.uniform(size=n)
             for key in ('ice', 'vce') for j in range(1, 6)}
        e.update(vfvd=vf, G1_prev=one, G1=(~pulse).astype(float),
                 G2_prev=one, G2=one, G3_prev=np.zeros(n), G3=pulse.astype(float))
        e.update(ice2_prev=one, ice2_prev2=one,
                 vce2_prev=2*one+vf, vce2_prev2=2*one+vf)
        e['ice5_prev'] = np.where(pulse, self.eps/2, -2.)
        e['vce5_prev'] = np.where(pulse, 2., 6.*e['ice5_prev']-vf)
        e['vce5_prev2'] = error - e['vce2_prev'] - e['vce2_prev2']
        e['ice5_prev2'] = (e['vce5_prev2'] + vf) / 6.
        e['ice1_prev'] = e['ice2_prev'] + e['ice5_prev']
        e['vce4_prev'] = e['vce2_prev'] + e['vce3_prev'] - e['vce5_prev']
        e['plus_prev'] = e['vce1_prev'] + e['vce5_prev']
        e['minus_prev'] = rng.uniform(size=n)
        self.env = e
        self.off = pulse & (self.index % 5 == 1) & (vf > 0)
        self.y = np.ones((n, 5), dtype=bool)
        self.y[self.off, 4] = False

    def rules(self, mode='project', support=2):
        return list(series_trials(self.env, self.train, self.valid, self.group, self.y,
                                  self.rails, self.eps, support, mode))

    def test_only_strict_positive_interior_projects_off(self):
        [(l, (add, veto, info))] = self.rules('supported')
        self.assertEqual((l, add), (5, 0))
        self.assertEqual(info['path'][:5], [2, 1, 3, 5, 4])
        self.assertEqual(info['driver']['resistance'], 2.)
        self.assertEqual(info['diode']['resistance'], 6.)
        self.assertEqual(info['fraction'], .25)
        self.assertEqual((info['fit_off'], info['check_off']), (4, 2))
        self.assertTrue(info['supported'])
        np.testing.assert_array_equal(evaluate(veto, self.env), self.off)
        for row, expected in enumerate(self.off):
            sample = {k: v[row] for k, v in self.env.items()}
            self.assertEqual(bool(evaluate(veto, sample)), expected)

    def test_projection_is_explicit_and_nontraining_labels_are_ignored(self):
        self.build(ideal=True)
        self.assertFalse(self.rules('supported'))
        before = self.rules()
        [(l, (_, veto, info))] = before
        self.assertEqual(l, 5)
        self.assertFalse(info['supported'])
        self.assertEqual((info['fit_off'], info['check_off']), (0, 0))
        np.testing.assert_array_equal(evaluate(veto, self.env), self.off)
        self.y[self.group == 1] = False
        self.group = self.index.copy()
        self.env['io_prev'] = -self.index.astype(float)
        self.env['ice1_prev'][30:] += 100.
        self.assertEqual(before, self.rules())

    def test_strict_support_and_disagreement(self):
        self.env['vce5_prev2'][1] -= 1.
        self.env['ice5_prev2'][1] -= 1./6.
        self.y[1, 4] = True
        self.assertFalse(self.rules('supported', support=4))
        self.assertTrue(self.rules('project', support=4))
        self.y[21, 4] = True
        self.assertFalse(self.rules())
        self.y[21, 4] = False
        self.y[22, 4] = False
        self.assertFalse(self.rules())

    def test_reject_inconsistent_path_or_on_slope(self):
        for key in ('ice1_prev', 'vce4_prev', 'plus_prev', 'vce5_prev', 'vce2_prev'):
            with self.subTest(key=key):
                self.build()
                self.env[key][20] += .1
                if key in ('vce5_prev', 'vce2_prev'):
                    self.env['vce4_prev'] = (self.env['vce2_prev'] + self.env['vce3_prev']
                                             - self.env['vce5_prev'])
                    self.env['plus_prev'] = self.env['vce1_prev'] + self.env['vce5_prev']
                self.assertFalse(self.rules())

    def test_missing_data_and_ambiguous_identification_abstain(self):
        for key in ('G1_prev', 'ice5_prev2', 'vce2_prev2', 'minus_prev', 'vfvd'):
            prior = self.env.pop(key)
            self.assertFalse(self.rules())
            self.env[key] = prior
        self.env['minus_prev'] = self.env['plus_prev'].copy()
        self.assertFalse(self.rules())
        with self.assertRaises(ValueError):
            self.rules('unknown')

    def test_swapped_channel_indices_preserve_decisions(self):
        # Swap the two free channels without changing any rule parameters.
        for name in ('ice', 'vce'):
            for suffix in ('_prev', '_prev2'):
                a, b = name+'4'+suffix, name+'5'+suffix
                if a in self.env:
                    self.env[a], self.env[b] = self.env[b], self.env[a]
                else:
                    self.env[a] = self.env.pop(b)
        self.y[:, [3, 4]] = self.y[:, [4, 3]]
        [(l, (_, veto, _))] = self.rules()
        self.assertEqual(l, 4)
        np.testing.assert_array_equal(evaluate(veto, self.env), self.off)
