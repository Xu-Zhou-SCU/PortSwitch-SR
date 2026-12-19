import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.role_contrasts import contrasts
from examples.polish_export import run
from portswitch_sr.dual_ports import fit_ports
from portswitch_sr.physics import Trace, evaluate, predict
from portswitch_sr.role_contrast import carrier_search, contrast_atoms
from portswitch_sr.search import fit, pack, permute, transform
from portswitch_sr.sweep import _validate_config


class RoleContrastTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(330)
        self.groups = np.repeat([1, 2], 400)
        self.env = {}
        for lag in ('_prev', '_prev2'):
            a, b, c, d, i, j, k = rng.normal(size=(7, len(self.groups)))
            for name, x in dict(vce1=a, vce2=b, vce3=c, vce4=d, ice1=i, ice2=j, ice3=k,
                                ice4=-k, Udcn1=b-c+d, Udcp1=a+c-d, io=i-j-k).items():
                self.env[name+lag] = x
        for k in range(1, 5):
            self.env[f'G{k}'] = np.ones(len(self.groups))
        self.spec = dict(channels=[2, 1, 4, 3], reverse=['io'],
                         ports=dict(Udcp1='Udcn1', Udcn1='Udcp1'))
        self.names = list(self.env)
        self.mapping, self.order = permute(self.names, self.spec, 4)
        self.info = fit_ports(self.env, self.groups, 4, [self.mapping])
        self.cfg = dict(iterations=0, steps=4, width=8, gap=2, blocks=3,
                        role_pool='compact', symmetries=[self.spec], tune=False)
        self.atoms = list(contrast_atoms(self.info))
        paths = np.column_stack([evaluate(a, self.env) > .5 for a in self.atoms])
        self.d = Trace(np.column_stack(list(self.env.values())), self.names,
                       1+paths.astype(np.int8), ['S1','S2','S3','S4'], self.groups)

    def test_single_matches_diagnostic(self):
        self.assertEqual(self.atoms, contrasts(self.info, self.names, compact=True)['rules'])
        for j, term in enumerate(self.atoms):
            np.testing.assert_array_equal(evaluate(transform(term, self.mapping), self.env),
                                          evaluate(self.atoms[self.order[j]-1], self.env))
        with self.assertRaises(ValueError):
            list(contrast_atoms(dict(self.info, W=[[1, 1, 1, 0]])))

    def test_multi_requires_partition(self):
        info = dict(self.info, lines=['a', 'b'], pairs={'a': [(0, 1, 2)], 'b': [(2, 3, 2)]})
        atoms = list(contrast_atoms(info))
        self.assertEqual(len(atoms), 4)
        for a, b in [(0, 1), (2, 3)]:
            self.assertEqual(atoms[a][1:], atoms[b][:0:-1])
            x = {k: np.zeros(8) for k in self.names}
            self.assertFalse(evaluate(atoms[a], x).any() or evaluate(atoms[b], x).any())
        for bad in [[], [(2, 3, 2), (3, 2, 2)], [(0, 3, 2)], [(3, 3, 2)]]:
            with self.assertRaises(ValueError):
                list(contrast_atoms(dict(info, pairs={'a': [(0, 1, 2)], 'b': bad})))

    def test_fit_excludes_validation_and_gap(self):
        valid = self.d.split(.2, 3)
        train = ~valid
        for k in (1, 2):
            train[k:] &= ~(valid[:-k] & (self.groups[k:] == self.groups[:-k]))
        self.d.X[~train, self.names.index('ice3_prev2')] += 100
        with patch('portswitch_sr.dual_ports.fit_ports', wraps=fit_ports) as learn:
            model, report = fit(self.d, port_direction='contrast', **self.cfg)
        np.testing.assert_array_equal(learn.call_args.args[1], self.groups[train])
        self.assertEqual(report['port_direction']['atoms'], 4)
        for name in self.d.channels:
            path = report[name+'.igbt']['carrier_contrast']
            self.assertTrue(path['replaced'])
            self.assertEqual(path['after'][0], 0)
        np.testing.assert_array_equal(predict(model, self.d.X), self.d.y)

    def test_path_veto(self):
        expr = ('pos', 'x')
        bits = lambda e: pack(np.broadcast_to(evaluate(e, {'x': np.array([1., -1., 1.])}), 3) > .5)
        orig = dict(expr=('not', ('pos', 'x')))
        trial, log = carrier_search(orig, [], [(bits(expr), expr)], bits, 1, 3, 4, 0, 3, 10)
        self.assertIs(trial, orig)
        self.assertEqual(log['rejected'], 1)

    def test_options(self):
        _validate_config(self.d, dict(self.cfg, port_direction='contrast'))
        for change in [dict(role_pool='off'), dict(symmetries=[])]:
            with self.assertRaises(ValueError):
                _validate_config(self.d, dict(self.cfg, port_direction='contrast', **change))

    def test_separate_export(self):
        model = Path(__file__).resolve().parents[1]/'desktop/models17/TNPC.json'
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'output'
            summary = run(model, output)
            self.assertLess(summary['trial']['operators'], summary['prior']['operators'])
            self.assertTrue((output/'model.c').is_file())
            with self.assertRaises(FileExistsError):
                run(model, output)
