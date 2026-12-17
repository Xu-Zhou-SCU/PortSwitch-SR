import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from portswitch_sr.comparison_bound import comparison_bound, main
from portswitch_sr.physics import Trace


def example():
    names = ['s1_prev', 's2_prev', 'G1', 'G1_prev', 'vfvd']
    names += [signal+lag for signal in ('vce1', 'vce2', 'ice1', 'ice2', 'io')
              for lag in ('_prev', '_prev2')]
    x = np.ones((4, len(names)))
    y = np.array([[0, 0], [0, 0], [0, 2], [1, 1]])
    return Trace(x, names, y, ['S1', 'S2'], np.array([1, 1, 2, 2]))


class TestComparisonBound(unittest.TestCase):
    def test_exact_minimum_and_tradeoff(self):
        t = example()
        base = np.ones_like(t.y)
        r = comparison_bound(t, base)
        self.assertEqual(r['classes'], 1)
        self.assertEqual(r['minimum_x'], 3)
        self.assertEqual(r['x_errors'], 5)
        self.assertEqual(r['new_if_fix_all'], 3)
        self.assertEqual(r['fixable_without_regression'], 0)
        self.assertEqual(r['by_group']['1']['minimum_x'], 0)
        self.assertEqual(r['by_group']['1']['fixable_without_regression'], 4)
        self.assertEqual(r['by_group']['2']['minimum_x'], 1)
        self.assertEqual(r['by_channel']['S1']['false_on'], 3)
        self.assertEqual(r['by_channel']['S2']['false_off'], 0)

    def test_class_key_includes_only_binary_baseline(self):
        t = example()
        b = np.ones_like(t.y)
        b[-1] = 2
        self.assertEqual(comparison_bound(t, b)['classes'], 1)
        b[-1] = 0
        self.assertEqual(comparison_bound(t, b)['classes'], 2)
        b[-1] = 1
        t.X[0, t.names.index('ice2_prev')] = .5
        self.assertEqual(comparison_bound(t, b)['classes'], 2)

    def test_reject_missing_lags_and_invalid_states(self):
        t = example()
        with self.assertRaises(ValueError):
            comparison_bound(replace(t, X=t.X[:, :-1], names=t.names[:-1]), t.y)
        with self.assertRaises(ValueError):
            comparison_bound(t, t.y[:, :1])
        with self.assertRaises(ValueError):
            comparison_bound(t, -t.y)
        t.X[0, 0] = 4
        with self.assertRaises(ValueError):
            comparison_bound(t, t.y)

    def test_cli_and_no_overwrite(self):
        t = example()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            model = dict(inputs=t.names, channels=t.channels, rules=[1, 1])
            (p/'model.json').write_text(json.dumps(model))
            np.savez(p/'dev.npz', X=t.X, names=t.names, y=np.where(t.y == 1, -1, t.y//2),
                     channels=t.channels, group=t.group)
            args = [str(p/'model.json'), str(p/'dev.npz'), '--out', str(p/'counts.json')]
            main(args)
            report = json.loads((p/'counts.json').read_bytes())
            self.assertEqual(report['minimum_x'], 3)
            with self.assertRaises(FileExistsError):
                main(args)
