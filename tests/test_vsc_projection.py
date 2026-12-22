"""Synthetic checks for three-phase projected current coordinates."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples.choose_shared import shared
from examples.vsc_projection import _balanced, fit_pairs, main, project_model
from portswitch_sr.physics import Trace, evaluate, predict


ROOT = Path(__file__).resolve().parents[1]


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT/'desktop/models17/VSC.json'
        cls.model = json.loads(cls.path.read_bytes())
        cls.specs = cls.model['search']['symmetries']
        cls.pairs = [['io14', 0, 3], ['io36', 2, 5], ['io52', 4, 1]]

    def synthetic(self):
        rng = np.random.default_rng(40)
        names = self.model['inputs']
        n = 96
        x = np.zeros((n, len(names)))

        def put(k, v):
            x[:, names.index(k)] = v

        for suffix in ('_prev', '_prev2'):
            dc = rng.uniform(.5, 1., n)
            put('udc'+suffix, dc)
            lines = rng.normal(size=(3, n))
            lines[-1] = -lines[0]-lines[1]
            for (name, j, k), value in zip(self.pairs, lines):
                v = rng.normal(size=n)
                i = rng.normal(size=n)
                put(name+suffix, value)
                put(f'vce{j+1}'+suffix, v)
                put(f'vce{k+1}'+suffix, dc-v)
                put(f'ice{j+1}'+suffix, value+i)
                put(f'ice{k+1}'+suffix, i)
        return Trace(x, names, np.zeros((n, 6)), self.model['channels'], np.arange(n)//48)

    def test_fit_is_label_free(self):
        t = self.synthetic()
        for target in (1, 2):
            t.y[:] = target
            self.assertEqual(fit_pairs(t, self.specs), self.pairs)
        # Keep arm-to-line identities but break the three-wire constraint.
        for name in ('io14_prev2', 'ice1_prev2'):
            t.X[:, t.names.index(name)] += 1.
        with self.assertRaises(ValueError):
            fit_pairs(t, self.specs)

    def test_current_projection(self):
        values = np.array([[1., 2., -3.], [-1., 2., -4.], [0., -0., 0.]])
        def run(v):
            env = dict(zip(('a', 'b', 'c'), v.T))
            return np.column_stack([evaluate(expr, env) for expr in _balanced(list(env))])
        result = run(values)
        np.testing.assert_allclose(result.sum(axis=1), 0., atol=1e-14)
        np.testing.assert_equal(result[[0, 2]], values[[0, 2]])
        np.testing.assert_allclose(run(-values[:, ::-1]), -result[:, ::-1])

    def test_reduction_and_schema(self):
        before = deepcopy(self.model)
        trial = project_model(self.model, self.pairs)
        self.assertEqual(before, self.model)
        for key in ('channels', 'inputs', 'stages', 'rules', 'state_codes'):
            self.assertEqual(before[key], trial[key])
        self.assertLess(shared(trial)[2]['ops'], shared(before)[2]['ops'])
        x = self.synthetic().X
        np.testing.assert_equal(predict(trial, x), predict(before, x))

    def test_invalid_graphs(self):
        for p in (self.pairs[:-1], self.pairs[:2]+self.pairs[:1],
                  [['io14', 3, 0]]+self.pairs[1:]):
            with self.assertRaises(ValueError):
                project_model(self.model, p)
        with self.assertRaises(ValueError):
            project_model(self.model, self.pairs, 'invalid')
        with self.assertRaises(ValueError):
            project_model(project_model(self.model, self.pairs), self.pairs)

    def test_exclusive_cli(self):
        t = self.synthetic()
        with tempfile.TemporaryDirectory() as folder:
            fit = Path(folder)/'fit.npz'
            out = Path(folder)/'trial'
            np.savez(fit, X=t.X, names=t.names, y=t.y, channels=t.channels, group=t.group)
            with patch.object(sys, 'argv', ['proj', str(self.path), str(fit), str(out)]):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            self.assertEqual(json.loads((out/'experiment.json').read_bytes())['pairs'], self.pairs)
            model = json.loads((out/'model.json').read_bytes())
            self.assertEqual((out/'model.c').read_bytes(), shared(model)[1].encode('ascii'))


if __name__ == '__main__':
    unittest.main()
