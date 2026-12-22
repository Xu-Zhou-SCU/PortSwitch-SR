import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from examples.error_overlap import compare_files, overlap


class ErrorOverlapTests(unittest.TestCase):
    def test_shared_conduction_does_not_require_identical_path(self):
        y = [[0, 1], [0, 2], [1, 2]]
        a = [[1, 0], [0, 1], [1, 0]]
        b = [[2, 0], [1, 2], [2, 2]]
        r = overlap(y, a, b, ['left', 'right'], [0, 1, 1])
        self.assertEqual((r['shared_false_on'], r['shared_false_off']), (1, 1))
        self.assertEqual((r['trial_only_on'], r['trial_only_off']), (1, 0))
        self.assertEqual((r['fixed'], r['regressed'], r['shared_x']), (1, 1, 2))
        self.assertEqual((r['trial_s'], r['trial_only_s']), (4, 2))
        self.assertEqual(r['by_group']['0']['by_channel']['right']['false_off'], 1)

    def test_missing_is_not_zero(self):
        with self.assertRaises(ValueError):
            overlap([[1]], [[0]], [[np.nan]], ['S1'], [0])

    def test_feedback_restarts_and_inputs_must_match(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            trace, ref, trial = [base / n for n in ['t.npz', 'a.json', 'b.json']]
            np.savez(trace, X=np.array([[0.], [1.], [1.]]), names=['s1_prev'],
                     y=[[-1], [-1], [-1]], group=[0, 0, 1], channels=['S1'])
            m = dict(inputs=['s1_prev'], channels=['S1'], rules=[1])
            ref.write_text(json.dumps(m))
            trial.write_text(json.dumps(dict(m, rules=['s1_prev'])))
            result = compare_files(trace, ref, trial, base / 'output')
            self.assertEqual(result['one_step']['trial_only_off'], 1)
            self.assertEqual(result['feedback']['trial_only_off'], 2)
            self.assertEqual(len((base / 'output/events.csv').read_text('utf-8-sig').splitlines()), 4)
            trial.write_text(json.dumps(dict(m, channels=['S2'])))
            with self.assertRaises(ValueError):
                compare_files(trace, ref, trial, base / 'bad')
            self.assertFalse((base / 'bad').exists())
