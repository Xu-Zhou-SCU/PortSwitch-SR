import json
import unittest
from dataclasses import replace

import numpy as np

from portswitch_sr.physics import Trace
from portswitch_sr.symmetry_audit import audit_symmetry


def example(pairs=False):
    rng = np.random.default_rng(54)
    rows, n = 64, (6 if pairs else 2)
    columns = {'vfvd': np.ones(rows)}
    for j in range(1, n+1):
        for field in (f'G{j}', f'G{j}_prev', f's{j}_prev'):
            columns[field] = rng.integers(0, 2, rows)
    for lag in ('_prev', '_prev2'):
        if pairs:
            dc = columns['udc'+lag] = rng.uniform(1, 2, rows)
            lines = rng.normal(size=(3, rows))
            lines -= lines.mean(axis=0)
            for j, line in enumerate(lines):
                a, b = j*2+1, j*2+2
                columns[f'io{a}{b}'+lag] = line
                v, i = rng.normal(size=(2, rows))
                columns[f'vce{a}'+lag], columns[f'vce{b}'+lag] = v, dc-v
                columns[f'ice{a}'+lag], columns[f'ice{b}'+lag] = i, i-line
        else:
            u, w, v, i, j = rng.normal(size=(5, rows))
            columns['Udcp1'+lag], columns['Udcn1'+lag] = u, w
            columns['io'+lag] = i-j
            columns['vce1'+lag], columns['vce2'+lag] = u-v, w+v
            columns['ice1'+lag], columns['ice2'+lag] = i, j
    names = list(columns)
    channels = [f'S{i+1}' for i in range(n)]
    trace = Trace(np.column_stack(list(columns.values())), names, np.zeros((rows, n)),
                  channels, np.repeat([0, 1], rows//2))
    model = dict(inputs=names, channels=channels, rules=[f'G{i+1}' for i in range(n)])
    return model, trace


class TestSymmetryAudit(unittest.TestCase):
    def test_reflection_and_older_current(self):
        model, data = example()
        model['rules'] = [['pos', 'io_prev2'], ['neg', 'io_prev2']]
        original = data.X.copy()
        result = audit_symmetry(model, data)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(len(result['rejected']), 2)
        dual = result['candidates'][1]
        self.assertEqual(dual['channels'], [2, 1])
        self.assertEqual(dual['reverse'], ['io'])
        self.assertEqual(dual['ports']['Udcp1'], 'Udcn1')
        self.assertEqual((dual['x_diff'], dual['s_diff']), (0, 0))
        self.assertEqual(dual['by_channel']['S1']['labels'], len(original))
        self.assertEqual(result['groups'], 2)
        np.testing.assert_array_equal(data.X, original)

    def test_conduction_by_group_and_channel(self):
        from portswitch_sr.symmetry_report import write_report
        import csv
        import tempfile
        from pathlib import Path

        model, data = example()
        data.y[::2, 0] = 2
        data.y[::2, 1] = 1
        data = replace(data, group=np.where(data.group == 0, '=1+1', 'b'))
        result = audit_symmetry(dict(model, rules=[1, 0]), data)
        dual = result['candidates'][1]['conduction']
        self.assertEqual((dual['false_on'], dual['false_off']), (32, 32))
        self.assertEqual((dual['fixed'], dual['regressed']), (64, 64))
        self.assertEqual(dual['by_group']['=1+1']['by_channel']['S1']['fixed'], 16)
        with tempfile.TemporaryDirectory() as tmp:
            write_report(tmp, result)
            with (Path(tmp)/'symmetry_groups.csv').open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 8)
            self.assertEqual({v['group'] for v in rows}, {'group==1+1', 'group=b'})
            self.assertEqual(sum(int(v['fixed']) for v in rows), 64)
            with self.assertRaises(FileExistsError):
                write_report(tmp, result)
        del dual['by_group']['b']
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            write_report(tmp, result)

    def test_pair_permutations_and_reference_reversals(self):
        model, data = example(True)
        result = audit_symmetry(model, data)
        self.assertEqual(len(result['candidates']), 12)
        self.assertEqual(len(result['rejected']), 36)
        for item in result['candidates']:
            self.assertIn(len(item['reverse']), (0, 3))
            self.assertEqual(item['s_diff'], 0)
        for item in result['rejected']:
            self.assertTrue(item['blocks'])
            self.assertIn(len(item['reverse']), (1, 2))

    def test_calibrated_comparison_is_separate(self):
        from pathlib import Path
        desktop = Path(__file__).resolve().parents[1]/'desktop'
        model = json.loads((desktop/'models17/VSC.json').read_bytes())
        params = json.loads((desktop/'vsc_calibration.json').read_bytes())
        _, trace = example(True)
        # Relabel the three synthetic pairs to the bundled input convention.
        spec = dict(channels=[1, 4, 3, 6, 5, 2],
                    ports={'io12': 'io14', 'io34': 'io36', 'io56': 'io52'})
        import re
        def relabel(key):
            for src, dst in spec['ports'].items():
                if key.startswith(src):
                    return dst+key[len(src):]
            return re.sub(r'^(G|s|ice|vce)([1-6])',
                          lambda m: m[1]+str(spec['channels'][int(m[2])-1]), key)
        columns = {relabel(k): col for k, col in zip(trace.names, trace.X.T)}
        X = np.column_stack([columns[k.replace('_prev3', '_prev2')] for k in model['inputs']])
        trace = replace(trace, names=model['inputs'], X=X)
        result = audit_symmetry(model, trace, calibration=params)
        self.assertEqual(len(result['candidates']), 12)
        self.assertEqual(sum(v['oriented']['orientation'] < 0 for v in result['candidates']), 6)
        for row in result['candidates']:
            self.assertEqual(row['labels'], row['oriented']['labels'])
            self.assertEqual(len(row['oriented']['by_channel']), 6)
            if row['oriented']['orientation'] > 0:
                self.assertEqual(row['s_diff'], row['oriented']['s_diff'])

    def test_state_and_conduction_are_distinct(self):
        model, data = example()
        for rule, expected in [([1, 2], (0, 128)), ([1, 0], (128, 128))]:
            result = audit_symmetry(dict(model, rules=rule), data)
            dual = result['candidates'][1]
            self.assertEqual((dual['x_diff'], dual['s_diff']), expected)

    def test_reject_missing_or_uninformative_data_and_large_order(self):
        model, data = example()
        names = data.names[:-1]
        with self.assertRaises(ValueError):
            audit_symmetry(dict(model, inputs=names), replace(data, names=names, X=data.X[:, :-1]))
        with self.assertRaises(ValueError):
            audit_symmetry(model, replace(data, X=np.zeros_like(data.X)))
        channels = [f'S{i+1}' for i in range(7)]
        with self.assertRaisesRegex(ValueError, '2 through 6'):
            audit_symmetry(dict(model, channels=channels), replace(
                data, channels=channels, y=np.zeros((len(data.X), 7))))


if __name__ == '__main__':
    unittest.main()
