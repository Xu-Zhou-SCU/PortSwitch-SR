"""Small artificial audit records exercise reporting, independent of model files."""
from copy import deepcopy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from portswitch_sr.symmetry_report import write_report


def sample():
    single = dict(labels=2, on=1, diode=1, igbt=0,
                  x_diff=0, s_diff=0, x_errors=1, s_errors=1)
    baseline = {k: v*2 for k, v in single.items()}
    baseline.update(channels=[1, 2], ports={}, reverse=[],
                    by_channel=dict(S1=single, S2=single.copy()))
    other = deepcopy(baseline)
    other.update(channels=[2, 1], reverse=['io'], s_diff=1)
    other['by_channel']['S2']['s_diff'] = 1
    return dict(groups=1, rows=2, rejected=[], candidates=[baseline, other])


def calibrated():
    data = sample()
    for i, r in enumerate(data['candidates']):
        a = r['oriented'] = deepcopy(data['candidates'][0])
        a.pop('oriented', None)
        a.update(channels=r['channels'], orientation=1-2*i,
                 determinant=float(1-2*i), changed_coefficients=i*2)
    return data


class TestSymmetryReport(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.html = self.out/'symmetry.html'
        self.csv = self.out/'symmetry.csv'

    def test_separate_path_and_conduction(self):
        text = write_report(self.out, sample())
        self.assertIn('X 1/1，S 0/1', text)
        content = self.html.read_text(encoding='utf8')
        self.assertIn('X 2，S 2', content)
        self.assertIn('预测相同不代表准确', content)
        self.assertIn('未提供模态校准', content)
        self.assertNotIn('相序校正', content)
        with self.csv.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[-1]['x_diff'], '0')
        self.assertEqual(rows[-1]['s_diff'], '1')
        self.assertEqual(rows[-1]['orientation'], '')

    def test_direction_is_not_port_reversal(self):
        data = calibrated()
        data['candidates'][1]['reverse'] = []
        old = deepcopy(data)
        text = write_report(self.out, data, 'VSC')
        self.assertIn('X 1/1，S 0/1', text)
        self.assertIn('相序校正后 X 1/1，S 1/1', text)
        self.assertIn('方向 −1，改变 2 个系数', self.html.read_text(encoding='utf8'))
        self.assertEqual(data, old)
        with self.csv.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[-1]['orientation'], '-1')
        self.assertEqual(rows[-1]['s_diff'], '0')

    def test_identity_only(self):
        data = sample()
        data['candidates'].pop()
        text = write_report(self.out, data)
        self.assertIn('无非恒等候选', text)
        self.assertNotIn('0/0', text)

    def test_same_channel_order_changed_ports(self):
        data = sample()
        data['candidates'][1].update(channels=[1, 2], ports={'a':'b', 'b':'a'}, reverse=[])
        self.assertIn('X 1/1，S 0/1', write_report(self.out, data))

    def test_escaping(self):
        data = sample()
        data['candidates'][1]['reverse'] = ['<script>', '=12+3']
        write_report(self.out, data, '<bad>')
        content = self.html.read_text(encoding='utf8')
        self.assertIn('&lt;bad&gt;', content)
        self.assertIn('&lt;script&gt;', content)
        self.assertNotIn('<script>', content)
        self.assertNotIn('=12+3', self.csv.read_text(encoding='utf8'))

    def test_no_clobber(self):
        for path in (self.csv, self.html):
            with self.subTest(path=path):
                path.write_text('original', encoding='utf8')
                with self.assertRaises(FileExistsError):
                    write_report(self.out, sample())
                self.assertEqual(path.read_text(encoding='utf8'), 'original')
                self.assertEqual(list(self.out.iterdir()), [path])
                path.unlink()

    def test_bad_measurements(self):
        mutations = [
            lambda d: d.update(rows=0), lambda d: d.update(groups=0),
            lambda d: d.update(candidates=[]),
            lambda d: d['candidates'].pop(0),
            lambda d: d['candidates'].append(deepcopy(d['candidates'][1])),
            lambda d: d['candidates'][0].update(channels=[1, 1]),
            lambda d: d['candidates'][0].update(x_diff=-1),
            lambda d: d['candidates'][0].update(s_errors=5),
            lambda d: d['candidates'][1].update(x_diff=True),
            lambda d: d['candidates'][1].update(x_errors=4),
            lambda d: d['candidates'][1]['by_channel'].pop('S1'),
            lambda d: d['candidates'][1]['by_channel']['S2'].update(s_diff=0),
            lambda d: d['candidates'][1]['oriented'].pop('orientation'),
            lambda d: d['candidates'][1]['oriented'].update(changed_coefficients=0),
            lambda d: d['candidates'][1]['oriented'].update(determinant=1.0),
            lambda d: d['candidates'][1].pop('oriented'),
        ]
        for i, mutate in enumerate(mutations):
            with self.subTest(case=i):
                data = calibrated()
                mutate(data)
                with self.assertRaises(ValueError):
                    write_report(self.out, data, 'VSC')
                self.assertEqual(list(self.out.iterdir()), [])
        with self.assertRaises(ValueError):
            write_report(self.out, sample(), 'VSC')


if __name__ == '__main__':
    unittest.main()
