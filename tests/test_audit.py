import json
import unittest

import numpy as np

from portswitch_sr.audit import compare_x


class TestPairedAudit(unittest.TestCase):
    def test_interleaved_groups_and_offsetting_changes(self):
        truth = np.array([[0, 1], [1, 0], [2, 0], [0, 2]])
        baseline = np.array([[1, 2], [0, 2], [1, 0], [2, 0]])
        candidate = np.array([[0, 0], [0, 0], [0, 2], [1, 1]])
        args = (truth, baseline, candidate, np.array(['S1', 'S2']), np.array([5, 7, 5, 7]))
        saved = [v.copy() for v in args]
        result = compare_x(*args)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        for original, value in zip(saved, args):
            np.testing.assert_array_equal(original, value)
        totals = dict(labels=8, baseline_x_errors=5, baseline_false_on=3,
                      baseline_false_off=2, x_errors=5, false_on=2, false_off=3,
                      fixed=3, regressed=3)
        group = result['by_group']['5']
        self.assertEqual(group['by_channel']['S1'], dict(
            labels=2, baseline_x_errors=1, baseline_false_on=1, baseline_false_off=0,
            x_errors=1, false_on=0, false_off=1, fixed=1, regressed=1))
        self.assertEqual((group['fixed'], group['regressed']), (1, 3))
        for field, value in totals.items():
            self.assertEqual(result[field], value)
            for report in [result, *result['by_group'].values()]:
                self.assertEqual(report[field], sum(v[field] for v in report['by_channel'].values()))
            for name, channel in result['by_channel'].items():
                self.assertEqual(channel[field], sum(
                    v['by_channel'][name][field] for v in result['by_group'].values()))

    def test_exact_float_codes_and_path_changes(self):
        result = compare_x([[1., 2., 0.]], [[2, 1, 0]], [[1., 1., 0.]],
                           ['S1', 'S2', 'S3'], ['run'])
        self.assertEqual(result['by_group']['run']['labels'], 3)
        for key in ('x_errors', 'baseline_x_errors', 'fixed', 'regressed'):
            self.assertEqual(result[key], 0)

    def test_each_input_is_checked_before_binarizing(self):
        for bad in ([[x]] for x in (-1, 3, 256, np.nan, np.inf, -np.inf, .5,
                                    np.nextafter(2., 1.), '1', 1j, None)):
            for index in range(3):
                args = [[[0]], [[1]], [[2]]]
                args[index] = bad
                with self.subTest(bad=bad, index=index), self.assertRaises(ValueError):
                    compare_x(*args, ['S1'], [0])
        with self.assertRaises(ValueError):
            compare_x([[1]], [[1]], np.ma.array([[1]], mask=True), ['S1'], [0])

    def test_empty_and_unequal_shapes(self):
        for bad in (np.empty((0, 1)), np.empty((1, 0)), [0], [[[0]]], 0):
            with self.subTest(shape=np.shape(bad)), self.assertRaises(ValueError):
                compare_x(bad, bad, bad, ['S1'], [0])
        with self.assertRaises(ValueError):
            compare_x([[0], [1]], [[0]], [[1], [2]], ['S1'], ['a', 'b'])

    def test_invalid_metadata(self):
        y = [[1, 0], [0, 2]]
        for channels in ('AB', ['A'], ['A', 'A'], [' ', 'B'], [None, 'B'], [['A'], ['B']]):
            with self.subTest(channels=channels), self.assertRaises(ValueError):
                compare_x(y, y, y, channels, [1, 2])
        for groups in ([1], [[1], [2]], ['run', None], ['run', ''], [1, np.nan],
                       [np.inf, 1], [1, '1'], np.ma.array([0, 1], mask=[False, True])):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                compare_x(y, y, y, ['A', 'B'], groups)
