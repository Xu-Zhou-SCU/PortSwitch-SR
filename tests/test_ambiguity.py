import json
import unittest

import numpy as np

from portswitch_sr.ambiguity import ambiguity_report
from portswitch_sr.physics import Trace


class AmbiguityTests(unittest.TestCase):
    def setUp(self):
        self.names = ['G2', 'G2_prev', 'G2_prev3', 's1_prev', 's2_prev2',
                      'vfvd', 'voltage_prev', 'branch_prev2']
        x = np.tile([1., 1., 0., 1., 2., .1, 3., -7.], (12, 1))
        self.truth = np.tile([1, 0], (12, 1))
        self.truth[0] = (0, 2)
        self.pred = self.truth.copy()
        self.pred[0] = (2, 0)
        self.groups = np.array(['private-id'] * len(x))
        self.groups[1] = 'another-id'
        # Rows 2 to 7 each disagree on exactly one discrete input.
        for j in range(6):
            x[2+j, j] = 0 if x[0, j] else 1
        x[8, -2:] = [3., -1.]
        x[9, -2:] = [6., -8.]
        x[10, -2:] = x[9, -2:]
        x[11, -2:] = [4., -7.]
        self.trace = Trace(x, self.names, self.truth, ['S1', 'S2'], self.groups)

    def test_both_directions_and_exact_columns(self):
        report = ambiguity_report(self.trace, self.pred)
        self.assertEqual((report['x_errors'], report['matched'], report['unmatched']), (2, 2, 0))
        self.assertEqual([w['false_on'] for w in report['witnesses']], [True, False])
        for j, w in enumerate(report['witnesses']):
            self.assertEqual((w['row'], w['channel_index'], w['neighbor_row']), (0, j, 11))
            self.assertEqual((w['candidates'], w['limiting_feature_index']), (4, 6))
            self.assertAlmostEqual(w['radius'], 1/7)
        text = json.dumps(report, allow_nan=False)
        self.assertNotIn('private-id', text)
        self.assertNotIn('branch_prev2', text)

    def test_per_channel_correctness_and_earliest_tie(self):
        # Neighbor 11 is correct only on channel 2. Candidate 9 wins the
        # channel 1 tie with row 10. Row 11 is itself another X error.
        self.pred[11, 0] = 0
        a, b, c = ambiguity_report(self.trace, self.pred)['witnesses']
        self.assertEqual((a['neighbor_row'], a['candidates']), (9, 3))
        self.assertEqual((b['neighbor_row'], b['candidates']), (11, 4))
        self.assertEqual(a['radius'], 1/3)
        self.assertIsNone(c['neighbor_row'])
        self.assertIsNone(c['radius'])

    def test_zero_error_and_missing_opposite_class(self):
        good = ambiguity_report(self.trace, self.truth)
        self.assertEqual(good['witnesses'], [])
        self.assertIsNone(good['min_radius'])
        self.groups[0] = 'alone'
        bad = ambiguity_report(self.trace, self.pred)
        self.assertEqual((bad['matched'], bad['unmatched']), (0, 2))
        self.assertIsNone(bad['max_radius'])
        self.assertTrue(all(w['candidates'] == 0 for w in bad['witnesses']))

    def test_extremes_and_zero_signs(self):
        high = np.finfo(float).max
        tiny = np.nextafter(0., 1.)
        for a, b, expected in [(0., -0., 0.), (0., tiny, 1.), (-high, high, 1.),
                               (high, high/2, 1/3), (-tiny, -tiny*2, 1/3)]:
            with self.subTest(a=a, b=b):
                trace = Trace(np.array([[a], [b]]), ['i_prev'], np.array([[0], [2]]),
                              ['S1'], np.zeros(2))
                with np.errstate(all='raise'):
                    r = ambiguity_report(trace, [[1], [1]])
                self.assertEqual(r['min_radius'], expected)
                self.assertEqual(r['max_radius'], expected)

    def test_models_and_aligned_matrices(self):
        model = dict(inputs=self.names, channels=['S1', 'S2'], rules=[2, 0])
        self.assertEqual(ambiguity_report(self.trace, self.pred),
                         ambiguity_report(self.trace, model=model))
        for change in (dict(inputs=self.names[::-1]), dict(channels=['S2', 'S1'])):
            with self.assertRaises(ValueError):
                ambiguity_report(self.trace, model={**model, **change})
        with self.assertRaises(ValueError):
            ambiguity_report(self.trace)
        with self.assertRaises(ValueError):
            ambiguity_report(self.trace, self.pred, model=model)

    def test_exact_only_and_chunk_boundary(self):
        n = 4100
        x = np.ones((n, 1))
        y = np.ones((n, 1), dtype=int)
        y[0, 0] = 0
        trace = Trace(x, ['G1'], y, ['S1'], np.zeros(n))
        pred = np.ones_like(y)
        witness = ambiguity_report(trace, pred)['witnesses'][0]
        self.assertEqual((witness['neighbor_row'], witness['radius']), (1, 0.))
        self.assertIsNone(witness['limiting_feature_index'])
        trace.names[0] = 'U_prev'
        x[1:-1] *= 2
        witness = ambiguity_report(trace, pred)['witnesses'][0]
        self.assertEqual((witness['neighbor_row'], witness['radius']), (n-1, 0.))

    def test_invalid_and_excessive_inputs_are_rejected(self):
        for kw in [dict(max_rows=11), dict(max_errors=1), dict(max_rows=False),
                   dict(max_errors=0), dict(max_errors=1.5)]:
            with self.assertRaises(ValueError):
                ambiguity_report(self.trace, self.pred, **kw)
        for bad in [self.pred[:-1], -np.ones_like(self.pred), np.full_like(self.pred, 3)]:
            with self.assertRaises(ValueError):
                ambiguity_report(self.trace, bad)
        self.trace.X[3, 0] = np.nan
        with self.assertRaises(ValueError):
            ambiguity_report(self.trace, self.pred)
