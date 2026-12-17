"""All signals below are generated, including the sensor perturbations."""
import unittest

import numpy as np

from portswitch_sr.current_balance import correct_relative_gain


def example(n=3):
    rng = np.random.default_rng(184)
    a = rng.normal(size=(n-1, 512))
    lines = np.vstack((a, -a.sum(axis=0)))
    terms, truth = {}, {}
    gains = np.linspace(.997, 1.003, n)
    for i, (line, gain) in enumerate(zip(lines, gains)):
        j, k = 2*i+1, 2*i+2
        lower = rng.normal(size=512)
        for role, values in [(f'io{j}{k}', line), (f'ice{j}', line+lower), (f'ice{k}', lower)]:
            for lag, suffix in enumerate(('_prev', '_prev2', '_prev3')):
                key = role+suffix
                truth[key] = np.roll(values, lag)
                terms[key] = gain*truth[key]
    terms['G1'] = (a[0] > 0).astype(float)
    names = list(terms)
    rng.shuffle(names)
    return np.column_stack([terms[k] for k in names]), names, truth, gains


class TestCurrentBalance(unittest.TestCase):
    def test_all_lags_and_unobservable_common_scale(self):
        for n in [3, 4]:
            a, names, truth, gains = example(n)
            before = a.copy()
            b, report = correct_relative_gain(a, names)
            self.assertEqual(report['corrected_rows'], 256)
            np.testing.assert_array_equal(a, before)
            np.testing.assert_array_equal(a[:256], b[:256])
            for j, name in enumerate(names):
                if name in truth:
                    np.testing.assert_allclose(b[256:, j], truth[name][256:]/np.mean(1/gains),
                                               rtol=1e-12, atol=1e-14)
                else:
                    np.testing.assert_array_equal(b[:, j], a[:, j])

    def test_stops_before_mismatch_and_has_no_lookahead(self):
        a, names, _, _ = example()
        original, _ = correct_relative_gain(a, names)
        for name in ['io34_prev', 'ice2_prev2', 'ice6_prev3']:
            changed = a.copy()
            changed[300, names.index(name)] += .1
            actual, meta = correct_relative_gain(changed, names)
            self.assertEqual(meta['corrected_rows'], 44)
            np.testing.assert_array_equal(actual[:300], original[:300])
            np.testing.assert_array_equal(actual[300:], changed[300:])
        drift = a.copy()
        cols = [i for i, name in enumerate(names) if name.startswith(('io12_', 'ice1_', 'ice2_'))]
        drift[350:, cols] *= 1.001
        self.assertEqual(correct_relative_gain(drift, names)[1]['corrected_rows'], 94)

    def test_reject_poor_excitation_quantization_and_different_scales(self):
        a, names, _, _ = example()
        bad = a.copy()
        bad[:, names.index('io12_prev')] *= 1.001
        for x in [bad, a[:256], np.zeros_like(a), np.tile(a[1], (512, 1)),
                  a.astype(np.float16).astype(float)]:
            b, meta = correct_relative_gain(x, names)
            self.assertFalse(meta['applied'])
            np.testing.assert_array_equal(b, x)

    def test_schema_and_finite_values(self):
        a, names, _, _ = example()
        for orig, alt in [('io12_prev', 'io34_prev'), ('ice1_prev2', 'vce1_prev2'),
                          ('io56_prev', 'io45_prev')]:
            with self.assertRaises(ValueError):
                correct_relative_gain(a, [alt if n == orig else n for n in names])
        with self.assertRaises(ValueError):
            correct_relative_gain(a, names, prefix=2)
        a[0, 0] = np.nan
        with self.assertRaises(ValueError):
            correct_relative_gain(a, names)

    def test_group_reset_and_cli(self):
        import json
        from pathlib import Path
        import tempfile

        from portswitch_sr.current_balance import main, evaluate_balance
        from portswitch_sr.physics import Trace

        a, names, _, _ = example()
        channels = ['S1']
        model = dict(inputs=names, channels=channels, rules=[['pos', 'io12_prev']])
        groups = np.repeat([1, 2], len(a)//2)
        y = np.zeros((len(a), 1))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'m.json').write_text(json.dumps(model))
            np.savez(p/'d.npz', X=a, names=names, group=groups, channels=channels, y=y)
            args = [str(p/'m.json'), str(p/'d.npz'), '--prefix', '64', '--out', str(p/'v.json')]
            main(args)
            report = json.loads((p/'v.json').read_bytes())
            self.assertEqual(report['feedback']['labels'], len(a))
            for group in ('1', '2'):
                self.assertEqual(report['calibration'][group]['corrected_rows'], 192)
            with self.assertRaises(FileExistsError):
                main(args)
        with self.assertRaises(ValueError):
            evaluate_balance(model, Trace(a, names, y, channels, np.arange(len(a)) % 2))
