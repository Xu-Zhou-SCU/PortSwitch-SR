import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.role_contrasts import contrasts, kernel, run
from portswitch_sr.dual_ports import fit_ports
from portswitch_sr.physics import evaluate
from portswitch_sr.search import permute, transform


class ContrastTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(32)
        self.env = {}
        self.group = np.repeat([0, 1], 80)
        for lag in ('_prev', '_prev2'):
            a, b, c, d, i, j, k = rng.normal(size=(7, len(self.group)))
            values = dict(vce1=a, vce2=b, vce3=c, vce4=d, ice1=i, ice2=j, ice3=k, ice4=-k,
                          Udcn1=b-c+d, Udcp1=a+c-d, io=i-j-k)
            self.env.update({key+lag: v for key, v in values.items()})
        self.names = list(self.env)
        self.spec = dict(channels=[2, 1, 4, 3], reverse=['io'],
                         ports=dict(Udcn1='Udcp1', Udcp1='Udcn1'))
        self.mapping, self.order = permute(self.names, self.spec, 4)
        self.info = fit_ports(self.env, self.group, 4, [self.mapping])

    def test_roles_and_mirror(self):
        full, small = [contrasts(self.info, self.names, compact=k) for k in (False, True)]
        self.assertEqual(len(full['channels']), 24)
        self.assertEqual(small['channels'], ['power1', 'power2', 'level3', 'level4'])
        self.assertLess(kernel(small)[1], kernel(full)[1])
        for name, expr, dest in zip(small['channels'], small['rules'], self.order):
            self.assertEqual(expr, full['rules'][full['channels'].index(name)])
            np.testing.assert_array_equal(evaluate(transform(expr, self.mapping), self.env),
                                          evaluate(small['rules'][dest-1], self.env))

    def test_strict_and_scale(self):
        info = dict(self.info, pairs={'io': [(2, 3, 1), (3, 2, 1)]})
        small = contrasts(info, self.names, compact=True)
        self.assertFalse(any(evaluate(e, self.env).any() for e in small['rules']))
        zeros = {k: np.zeros(len(self.group)) for k in self.names}
        full = contrasts(self.info, self.names, compact=False)
        self.assertFalse(any(evaluate(e, zeros).any() for e in full['rules']))

    def test_ineligible(self):
        for change in [dict(lines=['io', 'extra']), dict(W=[[1, 1, .5, .5]]),
                       dict(W=[[0, 1, 0, 0]])]:
            with self.assertRaises(ValueError):
                contrasts(dict(self.info, **change), self.names, compact=True)

    def test_cli_unlabelled(self):
        with tempfile.TemporaryDirectory() as temp:
            data, plan, output = (Path(temp)/key for key in ('x.npz', 'plan.json', 'bits'))
            np.savez(data, names=self.names, group=self.group, X=np.column_stack(list(self.env.values())))
            plan.write_text(json.dumps(dict(common=dict(symmetries=[self.spec]))))
            summary = run(data, plan, output)
            self.assertEqual(summary, json.loads((output/'schema.json').read_bytes()))
            self.assertEqual(self.names, summary['inputs'])
            for key in ('roles', 'full'):
                source = (output/(key+'.c')).read_text(encoding='ascii')
                self.assertEqual(source.count('    bits['), len(summary[key]['bits']))
                self.assertIn('int step(', source)
            with self.assertRaises(FileExistsError):
                run(data, plan, output)
