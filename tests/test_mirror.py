import unittest

import numpy as np

from portswitch_sr.mirror import augment, mirror, reversal
from portswitch_sr.physics import Trace, predict
from portswitch_sr.search import fit
from portswitch_sr.sweep import _settings, _subset


class TestSignedMirror(unittest.TestCase):
    def setUp(self):
        names = ['G1', 'G2', 'G1_prev', 'G2_prev', 's1_prev', 's2_prev', 'vfvd']
        for suffix in ('_prev', '_prev2'):
            names.extend(k + suffix for k in ('io', 'Udcp1', 'Udcn1', 'ice1', 'ice2', 'vce1', 'vce2'))
        x = np.zeros((55, len(names)))
        x[:, names.index('io_prev')] = -0.
        x[:, names.index('io_prev2')] = -3.
        for k in ('G2', 'G1_prev', 's1_prev', 'Udcp1_prev2', 'vce1_prev', 'ice2_prev2'):
            x[:, names.index(k)] = 1.
        y = np.tile([1, 2], (len(x), 1)).astype(np.int8)
        self.data = Trace(x, names, y, ['S1', 'S2'], np.repeat(['dev', 'outer'], [31, 24]),
                          np.arange(len(x), dtype=float))
        self.dual = dict(channels=[2, 1], reverse=['io'],
                         ports={'Udcp1': 'Udcn1', 'Udcn1': 'Udcp1'})

    def test_complete_transform_and_inverse(self):
        t = self.data
        u = mirror(t, [self.dual])
        for key in ('G1', 'G2_prev', 's2_prev', 'Udcn1_prev2', 'vce2_prev', 'ice1_prev2'):
            self.assertTrue(np.all(u.X[:, t.names.index(key)] == 1))
        self.assertTrue(np.all(u.X[:, t.names.index('io_prev2')] == 3))
        self.assertFalse(np.any(np.signbit(u.X[:, t.names.index('io_prev')])))
        np.testing.assert_array_equal(u.y, t.y[:, ::-1])
        twice = mirror(u, [self.dual])
        for key in ('X', 'y', 'group', 'time'):
            self.assertEqual(getattr(t, key).tobytes(), getattr(twice, key).tobytes())

    def test_no_overlap_or_history_leakage(self):
        t = self.data
        u = augment(t, [self.dual])
        self.assertEqual(len(np.unique(u.group)), 4)
        np.testing.assert_array_equal(u.split(.25, 3), np.tile(t.split(.25, 3), 2))
        train = _subset(t, t.group != 'outer')
        a = augment(train, [self.dual])
        self.assertEqual(len(a.X), 62)
        self.assertEqual(a.time.max(), 30)
        no_time = Trace(train.X, train.names, train.y, train.channels, train.group)
        self.assertIsNone(augment(no_time, [self.dual]).time)

    def test_requires_unique_signed_involution(self):
        for transformations in ([], [self.dual] * 2, [dict(channels=[2, 1])]):
            with self.assertRaises(ValueError):
                mirror(self.data, transformations)
        with self.assertRaisesRegex(ValueError, 'involution'):
            reversal(['io_prev'], ['S1', 'S2', 'S3'], [dict(channels=[2, 3, 1], reverse=['io'])])
        with self.assertRaisesRegex(ValueError, 'involution'):
            reversal(['io1_prev', 'io2_prev'], ['S1', 'S2'],
                     [dict(channels=[2, 1], reverse=['io1'], ports={'io1': 'io2', 'io2': 'io1'})])

    def test_reject_bad_plan_before_launch(self):
        for value in (True, 'yes', 1, None):
            with self.assertRaises(ValueError):
                _settings(self.data, dict(seeds=[1], methods=dict(trial=dict(mirror_training=value))))

    def test_opt_in_matches_explicit_training(self):
        kwargs = dict(iterations=0, steps=1, tune=False, symmetries=[self.dual])
        original = self.data.X.tobytes()
        base, _ = fit(self.data, **kwargs)
        inactive, _ = fit(self.data, mirror_training=False, **kwargs)
        self.assertEqual(base, inactive)
        enabled, details = fit(self.data, mirror_training=True, **kwargs)
        self.assertTrue(enabled['search'].pop('mirror_training'))
        self.assertEqual(details['mirror_training'], dict(original_rows=55, total_rows=110))
        paired, _ = fit(augment(self.data, [self.dual]), **kwargs)
        self.assertEqual(enabled, paired)
        np.testing.assert_array_equal(predict(enabled, self.data.X), self.data.y)
        self.assertEqual(self.data.X.tobytes(), original)
