"""Synthetic training-only checks for the optional port-current band fit."""
import copy
import json
import unittest

import numpy as np

from portswitch_sr.physics import Trace, predict
from portswitch_sr.port_band import fit_port_bands


class TestPortBand(unittest.TestCase):
    def setUp(self):
        self.spec = dict(channels=[2, 1], reverse=['io7'])
        self.names = ['G1', 'G2', 'io7_prev', 'trip_prev']
        self.channels = ['S1', 'S2']
        self.model = dict(inputs=self.names, channels=self.channels,
                          rules=[['mul', 2, ['pos', g]] for g in self.names[:2]])
        rows, answers = [], []
        for side in [0, 1]:
            for current, state in [(-1., 2), (.25, 1), (.75, 1), (1.5, 2)]:
                gates = [1-side, side]
                rows.append(gates + [(-1)**side * current, 0.])
                answers.append([state * g for g in gates])
        self.X = np.array(rows, dtype=float)
        self.Y = np.array(answers, dtype=np.int8)

    def fit(self):
        trace = Trace(self.X, self.names, self.Y, self.channels, np.zeros(len(self.X)))
        return fit_port_bands(self.model, trace, self.spec)

    def test_oriented_fit_boundaries_and_serialization(self):
        source = copy.deepcopy(self.model)
        result, report = self.fit()
        self.assertEqual(source, self.model)
        self.assertEqual(report['accepted'], 1)
        result = json.loads(json.dumps(result, allow_nan=False))
        np.testing.assert_array_equal(predict(result, self.X), self.Y)
        band = report['pairs'][0]['band']
        lo, hi = band['low'], band['high']
        self.assertEqual((lo, hi), (-.375, 1.125))
        edges = [[1, 0, lo, 0], [0, 1, -lo, 0], [1, 0, hi, 0], [0, 1, -hi, 0]]
        np.testing.assert_array_equal(predict(result, edges), [[2, 0], [0, 2]]*2)
        self.model = result
        self.assertIs(self.fit()[0], result)

    def test_no_upper_or_lower_support(self):
        reference = self.X.copy()
        for i in (0, 3):
            self.X = reference.copy()
            self.X[[i, i+4], 2] = 0.
            if i == 0:
                self.X[[i, i+4], 2] = [1.5, -1.5]
            self.assertIs(self.fit()[0], self.model)

    def test_inside_correct_igbt_vetoes_change(self):
        self.X = np.vstack((self.X, [1, 0, .5, 0]))
        self.Y = np.vstack((self.Y, [2, 0]))
        proposal, stats = self.fit()
        self.assertIs(proposal, self.model)
        self.assertEqual(stats['pairs'][0]['checks'][0]['added'], 1)

    def test_mirrored_x_mismatch(self):
        self.model['rules'][0] = 0
        self.assertIs(self.fit()[0], self.model)

    def test_quantization_can_veto_real_values(self):
        self.X[[0, 4], 2] = [.249999, -.249999]
        self.assertIs(self.fit()[0], self.model)

    def test_fp16_training_repair_without_nominal_change(self):
        self.names.extend(['ice1_prev', 'ice2_prev'])
        signals = np.where(self.Y == 1, 4.45e-7, 1e-7)
        self.X = np.column_stack([self.X, signals])
        self.model['rules'] = [
            ['mul', ['pos', gate], ['add', 1, ['gt', 4.44e-7, sensor]]]
            for gate, sensor in zip(self.names[:2], self.names[-2:])]
        fitted, stats = self.fit()
        self.assertEqual(stats['accepted'], 1)
        checks = stats['pairs'][0]['checks']
        self.assertEqual([v['fixed'] for v in checks], [0, 0, 4])
        np.testing.assert_array_equal(predict(fitted, self.X), self.Y)
        half = self.X.astype(np.float16).astype(float)
        np.testing.assert_array_equal(predict(fitted, half), self.Y)

    def test_invalid_precision_and_nonfinite(self):
        self.X[0, 2] = 1e8
        self.assertIn('abstained', self.fit()[1])
        self.X[0, 2] = np.nan
        with self.assertRaises(ValueError):
            self.fit()

    def test_no_feedback_drift(self):
        self.names.extend(['s1_prev', 's2_prev'])
        self.X = np.column_stack([self.X, self.Y])
        self.model['rules'][1] = ['pos', 's2_prev']
        model, result = self.fit()
        self.assertIs(model, self.model)
        self.assertEqual(result['abstained'], 'state feedback')

    def test_invalid_roles_gate_and_truth(self):
        for invalid in ({}, {'channels': [2, 2], 'reverse': ['io7']},
                        {'channels': [2, 1], 'reverse': ['io']}):
            self.spec = invalid
            with self.assertRaises(ValueError):
                self.fit()
        self.spec = dict(channels=[2, 1], reverse=['io7'])
        self.X[1, 0] = .5
        with self.assertRaises(ValueError):
            self.fit()
        self.X[1, 0] = 1
        self.Y[1, 0] = -1
        with self.assertRaises(ValueError):
            self.fit()

    def test_unseen_gate_and_diode_support(self):
        self.model['rules'] = [
            ['where', ['pos', 'trip_prev'], 1, ['mul', 2, ['pos', g]]]
            for g in self.names[:2]]
        fitted, stats = self.fit()
        self.assertEqual(stats['accepted'], 1)
        rng = np.random.default_rng(39)
        inputs = rng.integers(0, 2, size=(1024, 4)).astype(float)
        inputs[:, 2] = rng.normal(size=len(inputs))
        states = predict(fitted, inputs)
        np.testing.assert_array_equal(states > 0, predict(self.model, inputs) > 0)
        self.assertFalse(np.any((states == 2) & (inputs[:, :2] == 0)))
        mirrored = inputs[:, [1, 0, 2, 3]].copy()
        mirrored[:, 2] *= -1
        np.testing.assert_array_equal(states, predict(fitted, mirrored)[:, ::-1])


if __name__ == '__main__':
    unittest.main()
