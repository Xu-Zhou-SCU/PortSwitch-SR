"""Only local voltage/current pairs and fitting samples can supply evidence."""
import json
import unittest

import numpy as np

from portswitch_sr.physics import predict, evaluate
from portswitch_sr.underflow import protect


class SignedHistory(unittest.TestCase):
    def setUp(self):
        self.train = np.arange(24) % 3 != 0
        self.u = np.linspace(.33, 1.4, len(self.train))
        self.drop = np.full(len(self.u), .1)
        self.g = 2.**-25
        self.names = ['vce1_prev', 'ice1_prev', 'vfvd']
        self.model = dict(inputs=self.names, format='portswitch-sr/1',
                          channels=['S1', 'S2'],
                          rules=[('pos', 'ice1_prev'), ('neg', 'ice1_prev')])

    def recover(self, mode='paired', shift=0, current=None, drop=None):
        if drop is None:
            drop = self.drop
        if current is None:
            current = self.g * (self.u + shift*drop)
        env = dict(zip(self.names, (self.u, current, drop)))
        model, report = protect(self.model, env, self.train, ~self.train, 1e-6, 10, mode)
        return json.loads(json.dumps(model, allow_nan=False)), report

    def test_signs_and_negative_zero(self):
        values = np.array([0., -0., 1., -1., 2.**-100, -2.**-100])
        np.testing.assert_array_equal(evaluate(('signbit', 'x'), dict(x=values)),
                                      [0, 1, 0, 1, 0, 1])
        graph, _ = self.recover()
        rows = [[u, i, 0.] for u in (0., -0., -.5) for i in (0., -0.)]
        np.testing.assert_array_equal(predict(graph, rows)[:, 1], [0, 0, 0, 1, 0, 1])

    def test_observed_signed_zero_disables_reverse_proposal(self):
        self.u[1] = -0.
        currents = self.g * self.u
        graph, audit = self.recover(current=currents, drop=np.zeros_like(self.u))
        self.assertEqual(audit['signed'], [])
        np.testing.assert_array_equal(predict(graph, [[-0., -0., 0.]]), [[0, 0]])

    def test_no_reverse_reconstruction_with_a_forward_drop(self):
        for mode in ('polarity', 'paired'):
            graph, _ = self.recover(mode)
            x = [[u, -0., vf] for u in (-0., -.001, -1.) for vf in (1e-12, .1)]
            self.assertFalse(predict(graph, x).any())

    def test_signed_current_never_becomes_positive(self):
        graph, _ = self.recover()
        x = [[.5, 0., .1], [.5, -0., .1]]
        np.testing.assert_array_equal(predict(graph, x), [[1, 0], [0, 0]])

    def test_voltage_identifies_both_offset_directions(self):
        for shift in (-1, 0, 1):
            graph, audit = self.recover(shift=shift)
            self.assertEqual(audit['shifts']['ice1_prev'], shift)
            self.assertAlmostEqual(audit['slopes']['ice1_prev']/self.g, 1.)
            x = [[.95, 0., .1], [1.05, 0., .1], [.2, 0., .1]]
            np.testing.assert_array_equal(predict(graph, x)[:, 0],
                                          [int(shift <= 0), int(shift < 0), 0])

    def test_modes_are_separate(self):
        x = [[.7, 0., .1], [-0., -0., 0.]]
        for mode, expected in [('leakage', [0, 0]), ('polarity', [0, 1]),
                               ('affine', [1, 0]), ('paired', [1, 1])]:
            graph, _ = self.recover(mode, shift=1)
            np.testing.assert_array_equal(predict(graph, x).diagonal(), expected)

    def test_check_disagreement_rejects_voltage_law(self):
        current = self.g*(self.u+self.drop)
        current[~self.train] *= 1.001
        graph, audit = self.recover(current=current)
        self.assertEqual(audit['shifts'], {})
        self.assertFalse(predict(graph, [[.7, 0., .1]]).any())

    def test_nonzero_measurements_keep_exact_magnitudes(self):
        graph, _ = self.recover(shift=1)
        i = np.array([-2.**-90, 2.**-90, -.2, .2])
        env = dict(zip(self.names, (np.sign(i), i, np.zeros_like(i))))
        np.testing.assert_array_equal(evaluate(graph['bindings'][0][1], env), i)

    def test_unseen_drop_has_no_offset_when_calibration_is_ideal(self):
        graph, audit = self.recover(drop=np.zeros_like(self.u))
        self.assertEqual(audit['shifts']['ice1_prev'], 0)
        self.assertEqual(predict(graph, [[.97, 0., .15]])[0, 0], 1)
