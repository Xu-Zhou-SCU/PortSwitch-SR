"""Exercise the optional third export and the guarded diagnostic CLI."""
import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from portswitch_sr.compact import compact_export, factored_kernel, _kernel
from portswitch_sr.current_balance import main
from portswitch_sr.physics import predict
from portswitch_sr.simplify import simplify


class FactoredTests(unittest.TestCase):
    def test_development_independent_graph_and_fixed_point(self):
        folder = Path(__file__).resolve().parents[1] / 'desktop' / 'models17'
        for filename in ['VSC', 'TNPC', 'NPC', 'ANPC']:
            raw = json.loads((folder/(filename+'.json')).read_bytes())
            m = simplify(raw)
            candidate, c, checks = factored_kernel(m)
            # A folded product no longer executes, even before the fixed point.
            removed = checks.get('folded_repeats', 0)
            self.assertGreaterEqual(checks['repeated_nodes'] + removed,
                                    _kernel(m)[1]['repeated_nodes'])
            if filename == 'VSC':
                self.assertEqual((checks['literal_folds'], removed), (30, 18))
                self.assertEqual(checks['repeated_nodes'], 487)
                self.assertEqual((checks['tables'], checks['coefficients']), (13, 2997))
                self.assertEqual(_kernel(candidate, wide=True)[1]['repeated_nodes'], 487)
            else:
                self.assertEqual(removed, 0)
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp)/'factored'
                stats = compact_export(raw, target, factor=True)
                self.assertLess(stats['after'], stats['before'])
                self.assertEqual((target/'model.c').read_text(), c)
                self.assertEqual(json.loads((target/'model.json').read_bytes()), candidate)
                with self.assertRaises(FileExistsError):
                    compact_export(raw, target, factor=True)

    def test_preserves_inv_checks_and_names(self):
        m = dict(format='portswitch-sr/2', inputs=['shared_0', 'x'], channels=['y'],
                 bindings=[['a', ['inv', 'x']]],
                 rules=[['and', ['pos', 'x'], ['or', ['pos', 'x'], ['neg', 'shared_0']]]])
        q, c, checks = factored_kernel(simplify(m))
        self.assertIn('!isfinite', c)
        with self.assertRaises(ValueError):
            predict(q, np.array([[0., 0.]]))
        np.testing.assert_array_equal(predict(q, np.array([[-1., 2.]])), [[1]])

    def test_reference_cli(self):
        names = ['vfvd', 'udc_prev', 'io12_prev', 'io34_prev', 'io56_prev']
        names.extend(f'{kind}{j}_prev' for kind in ('ice', 'vce') for j in range(1, 7))
        m = dict(inputs=names, channels=['S1'], rules=[['pos', 'io12_prev']])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'m.json').write_text(json.dumps(m))
            ref = json.dumps(dict(G=[1., 2., 3.], B=[0., 1., 2.])).encode()
            (p/'r.json').write_bytes(ref)
            np.savez(p/'t.npz', X=np.zeros((300, len(names))), names=names,
                     group=np.zeros(300), y=np.zeros((300, 1)), channels=['S1'])
            main([str(p/'m.json'), str(p/'t.npz'), '--trusted-reference', str(p/'r.json'),
                  '--out', str(p/'out.json')])
            report = json.loads((p/'out.json').read_bytes())
            self.assertEqual(report['reference_sha256'], hashlib.sha256(ref).hexdigest())
            self.assertEqual(report['feedback']['labels'], 300)
            self.assertFalse(report['calibration']['0.0']['applied'])
