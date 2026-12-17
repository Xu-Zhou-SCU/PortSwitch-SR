"""Synthetic series-current tests, independent of any converter layout."""
import json
import unittest

import numpy as np

from portswitch_sr.physics import evaluate, predict
from portswitch_sr.underflow import protect


class SeriesHistory(unittest.TestCase):
    def setUp(self):
        a = np.linspace(1., 2., 18)
        self.fit = np.arange(len(a)) < 12
        self.env = dict(ice7_prev=-a, ice7_prev2=-2*a,
                        ice12_prev=a, ice12_prev2=2*a,
                        vce7_prev=-a, vce7_prev2=-2*a,
                        vce12_prev=a, vce12_prev2=2*a, vfvd=a*0+.125)

    def graph(self, mode='series_trend', support=5):
        model = dict(inputs=list(self.env), channels=['S1', 'S2'],
                     rules=[('neg', 'ice7_prev'), ('neg', 'ice7_prev2')])
        fit, report = protect(model, self.env, self.fit, ~self.fit, 1.e-6, support, mode)
        return json.loads(json.dumps(fit)), report['series']

    def row(self, **changes):
        values = dict(ice7_prev=-0., ice7_prev2=-0., ice12_prev=0., ice12_prev2=0.,
                      vce7_prev=-.125, vce7_prev2=-.125,
                      vce12_prev=.2, vce12_prev2=.25, vfvd=.125)
        values.update(changes)
        return [values[k] for k in self.env]

    def test_modes_at_boundary_and_before_release(self):
        rows = [self.row(), self.row(vce12_prev=.1875),
                self.row(vce12_prev=.30), self.row(vce12_prev=.125)]
        for mode, expected in [('series', [1, 1, 1, 0]), ('series_wide', [0, 0, 1, 0]),
                               ('series_trend', [1, 0, 1, 0])]:
            graph, pairs = self.graph(mode)
            self.assertEqual(pairs, {'ice7_prev': 'ice12_prev', 'ice7_prev2': 'ice12_prev'})
            np.testing.assert_array_equal(predict(graph, rows)[:, 0], expected)

    def test_two_lags_two_zero_signs_and_reverse_voltage(self):
        model, _ = self.graph()
        rows = [self.row(), self.row(ice7_prev=0.), self.row(ice12_prev=-0.),
                self.row(ice12_prev=2.e-12), self.row(vce7_prev=-.124),
                self.row(ice7_prev2=0.), self.row(ice12_prev2=-0.)]
        np.testing.assert_array_equal(predict(model, rows), [
            [1, 1], [0, 1], [0, 1], [0, 1], [0, 1], [1, 0], [1, 0]])

    def test_nonzero_values_preserved(self):
        model, _ = self.graph()
        values = np.array([1.e-12, -1.e-12, 1., -1.])
        x = np.array([self.row(ice7_prev=i) for i in values])
        expr = dict(model['bindings'])['recovered_ice7_prev']
        np.testing.assert_array_equal(evaluate(expr, dict(zip(self.env, x.T))), values)

    def test_check_cannot_select_between_ambiguous_fit_partners(self):
        for suffix in ('', '2'):
            self.env['ice5_prev'+suffix] = self.env['ice12_prev'+suffix].copy()
        self.env['ice5_prev'][-1] *= 2
        self.assertFalse(self.graph()[1])

    def test_check_can_reject_matching_fit_both_lags_required(self):
        self.assertFalse(self.graph(support=13)[1])
        self.env['ice12_prev2'][-1] += 1.e-10
        self.assertFalse(self.graph()[1])
        del self.env['ice12_prev2']
        self.assertFalse(self.graph()[1])

    def test_no_trigger_on_true_zero_in_training(self):
        for name, value in zip(self.env, self.row()):
            self.env[name][3] = value
        self.assertFalse(self.graph()[1])

    def test_channel_permutation_keeps_result(self):
        expected = self.graph()[0]
        self.env = dict(reversed(list(self.env.items())))
        actual, _ = self.graph()
        np.testing.assert_array_equal(predict(expected, [self.row()[::-1]]),
                                      predict(actual, [self.row()]))
