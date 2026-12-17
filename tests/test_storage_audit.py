import unittest
from dataclasses import replace

import numpy as np

from examples.audit_storage import audit, store_history
from portswitch_sr.physics import Trace


class StorageReplay(unittest.TestCase):
    def setUp(self):
        x = np.array([[-1e-11, -1e-10, 0., 1.], [.7, .024, .123456789, 0.]])
        self.trace = Trace(x, ['vce1_prev', 'ice1_prev', 'vfvd', 'G1'],
                           np.array([[1], [0]], dtype=np.int8), ['S1'], np.zeros(2))
        self.old = dict(inputs=self.trace.names, channels=self.trace.channels, rules=[0])
        self.new = dict(self.old, rules=[('and', ('signbit', 'vce1_prev'),
                                         ('signbit', 'ice1_prev'))])

    def test_only_selected_fields_are_rounded(self):
        before = self.trace.X.copy()
        trace, info = store_history(self.trace, quantize='current')
        self.assertEqual(info['current']['underflow'], 1)
        self.assertTrue(np.signbit(trace.X[0, 1]))
        self.assertEqual(trace.X[0, 1], 0.)
        np.testing.assert_array_equal(trace.X[:, [0, 2, 3]], before[:, [0, 2, 3]])
        np.testing.assert_array_equal(self.trace.X, before)

    def test_losing_one_sign_loses_the_repair(self):
        for role in ('none', 'current', 'voltage', 'both'):
            report = audit(self.trace, self.old, self.new, clear_sign=role)
            self.assertEqual(report['candidate_zero_on_measured_x'], role == 'none')
            for mode in ('one_step', 'feedback'):
                r = report[mode]['by_group']['0.0']['by_channel']['S1']
                self.assertEqual(r['fixed'], int(role == 'none'))
                self.assertEqual(r['false_off'], int(role != 'none'))
                self.assertEqual(r['regressed'], 0)

    def test_overflow_and_missing_fields_rejected(self):
        for data in [replace(self.trace, X=self.trace.X * 1e9),
                     replace(self.trace, names=['other', *self.trace.names[1:]])]:
            with self.assertRaises(ValueError):
                store_history(data)

    def test_invalid_policy_and_incompatible_channels_rejected(self):
        for q, s in [('x', 'none'), ('current', 'both'), ('current', 'voltage'), ('both', 'x')]:
            with self.assertRaises(ValueError):
                store_history(self.trace, quantize=q, clear_sign=s)
        with self.assertRaises(ValueError):
            audit(self.trace, self.old, dict(self.new, channels=['S2']))

    def test_noncontiguous_group_rejected(self):
        t = self.trace
        trace = replace(t, X=np.tile(t.X, (2, 1)), y=np.tile(t.y, (2, 1)),
                        group=np.array([0, 1, 1, 0]))
        with self.assertRaises(ValueError):
            audit(trace, self.old, self.new)
