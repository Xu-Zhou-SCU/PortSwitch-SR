"""Synthetic tests for the optional, training-only gate-conditioned path fit."""
import copy
import json
import unittest

import numpy as np

from portswitch_sr.physics import Trace, predict
from portswitch_sr.gate_path import fit_gate_paths


class TestGatePath(unittest.TestCase):
    def setUp(self):
        self.names = ['G1', 'G2', 'G1_prev', 'G2_prev', 'io17_prev', 'trip_prev']
        self.spec = {'channels': [2, 1], 'reverse': ['io17']}
        self.channels = ['S1', 'S2']
        self.model = dict(inputs=self.names, channels=self.channels,
                          rules=[['mul', 2, ['pos', 'G1']], ['pos', 'G2']])
        rows, answers = [], []
        for side in [0, 1]:
            for prior, low, high in [(0, -3, -1), (1, -1, 3)]:
                for target, current in [(1, low), (2, high)]:
                    gates = [1-side, side]
                    rows.append(gates + [prior, prior, (-1)**side * current, 0])
                    answers.append([target * g for g in gates])
        self.X = np.array(rows, dtype=float)
        self.Y = np.array(answers, dtype=np.int8)

    def trace(self):
        return Trace(self.X, self.names, self.Y, self.channels, np.zeros(len(self.X)))

    def fit(self):
        return fit_gate_paths(self.model, self.trace(), self.spec)

    def test_pair_reference_and_equality(self):
        original = copy.deepcopy(self.model)
        fitted, report = self.fit()
        self.assertEqual(original, self.model)
        self.assertEqual(report['accepted'], 1)
        self.assertEqual(report['pairs'][0]['after'], 0)
        self.assertEqual([t['threshold'] for t in report['pairs'][0]['cuts']], [-2, 1])
        fitted = json.loads(json.dumps(fitted, allow_nan=False))
        np.testing.assert_array_equal(predict(fitted, self.X), self.Y)
        ties = [[1, 0, 0, 0, -2, 0], [0, 1, 0, 0, 2, 0],
                [1, 0, 1, 0, 1, 0], [0, 1, 0, 1, -1, 0]]
        np.testing.assert_array_equal(predict(fitted, ties), [[1, 0], [0, 1]]*2)

    def test_reversed_and_mixed_slopes(self):
        for gate in (0, 1):
            self.X[self.X[:, 2] == gate, 4] *= -1
            fitted, report = self.fit()
            self.assertEqual(report['accepted'], 1)
            np.testing.assert_array_equal(predict(fitted, self.X), self.Y)

    def test_without_both_paths_or_with_tied_current(self):
        self.X[:, 4] = 0.
        self.assertIs(self.fit()[0], self.model)
        self.Y[self.Y > 0] = 1
        self.assertIs(self.fit()[0], self.model)

    def test_no_disagreement_or_different_on_masks(self):
        self.model['rules'][0] = ['pos', 'G1']
        self.assertIs(self.fit()[0], self.model)
        self.model['rules'][0] = 0
        self.assertIs(self.fit()[0], self.model)

    def test_inactive_gate_diode_and_binding_liveness(self):
        self.model.update(format='portswitch-sr/2', bindings=[
            ['on1', ['or', ['pos', 'G1'], ['pos', 'trip_prev']]],
            ['oldpath', ['add', 1, ['pos', 'G1']]],
            ['old', ['mul', 'on1', 'oldpath']],
            ['safety', ['inv', ['add', 1., 'trip_prev']]]],
            rules=['old', ['or', ['pos', 'G2'], ['pos', 'trip_prev']]])
        fitted, report = self.fit()
        self.assertEqual(report['accepted'], 1)
        self.assertEqual([k for k, _ in fitted['bindings']], ['on1', 'safety'])
        unseen = np.array([[0., 0., 1., 1., 9., 1.], [0., 0., 1., 1., 9., 0.]])
        np.testing.assert_array_equal(predict(fitted, unseen), [[1, 1], [0, 0]])
        unseen[:, -1] = -1.
        with self.assertRaises(ValueError):
            predict(fitted, unseen)

    def test_previous_state_dependency_abstains(self):
        self.names.extend(['s1_prev', 's2_prev'])
        self.X = np.column_stack([self.X, self.Y])
        self.model['rules'][0] = ['pos', 's1_prev']
        fitted, report = self.fit()
        self.assertIs(fitted, self.model)
        self.assertEqual(report['abstained'], 'state feedback')

    def test_bad_role_map_gate_and_labels(self):
        for bad in ({}, dict(self.spec, reverse=[]), dict(self.spec, reverse=['io']),
                    dict(self.spec, channels=[2, 2]), dict(self.spec, channels=[1, True])):
            with self.assertRaises(ValueError):
                fit_gate_paths(self.model, self.trace(), bad)
        self.X[0, 2] = .5
        with self.assertRaises(ValueError):
            self.fit()
        self.X[0, 2] = 0
        self.Y[0, 0] = -1
        with self.assertRaises(ValueError):
            self.fit()

    def test_noninvolutive_ports_and_roles(self):
        self.names.extend(['a_prev', 'b_prev', 'c_prev'])
        self.X = np.column_stack([self.X, np.zeros((len(self.X), 3))])
        self.spec.update(ports={'a': 'b', 'b': 'c', 'c': 'a'})
        with self.assertRaises(ValueError):
            self.fit()
        self.spec = dict(channels=[2, 3, 1], reverse=['io17'])
        self.channels.append('S3')
        self.Y = np.column_stack([self.Y, np.zeros(len(self.Y))])
        self.model['rules'].append(0)
        self.names.extend(['G3', 'G3_prev'])
        self.X = np.column_stack([self.X, np.zeros((len(self.X), 2))])
        with self.assertRaises(ValueError):
            self.fit()

    def test_general_on_condition_unseen_inputs(self):
        self.model['rules'] = [
            ['where', ['pos', 'trip_prev'], 1, ['mul', 2., ['pos', 'G1']]],
            ['where', ['pos', 'trip_prev'], 1, ['pos', 'G2']]]
        fitted, report = self.fit()
        self.assertTrue(report['accepted'])
        rng = np.random.default_rng(19)
        test = rng.integers(0, 2, size=(512, len(self.names))).astype(float)
        test[:, 4] = rng.normal(size=len(test))
        states = predict(fitted, test)
        np.testing.assert_array_equal(states > 0, predict(self.model, test) > 0)
        self.assertFalse(((states == 2) & (test[:, :2] == 0)).any())
        swapped = test[:, [1, 0, 3, 2, 4, 5]].copy()
        swapped[:, 4] *= -1
        np.testing.assert_array_equal(states, predict(fitted, swapped)[:, ::-1])

    def test_adjacent_training_values(self):
        self.X[:, 4] = np.where(self.Y.sum(axis=1) == 1, 1., np.nextafter(1., 2.))
        self.X[:, 4] *= np.where(self.X[:, 0] > 0, 1., -1.)
        fitted, report = self.fit()
        self.assertEqual(report['accepted'], 1)
        np.testing.assert_array_equal(predict(fitted, self.X), self.Y)


if __name__ == '__main__':
    unittest.main()
