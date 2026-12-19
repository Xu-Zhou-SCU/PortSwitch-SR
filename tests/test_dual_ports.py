import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.derive_ports import run
from portswitch_sr.dual_ports import fit_ports, directions
from portswitch_sr.search import permute


class DualPortsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(940)
        self.groups = np.repeat([0, 1], 80)
        self.env = {}
        for suffix in ('_prev', '_prev2'):
            a, b, i, j = rng.normal(size=(4, len(self.groups)))
            columns = dict(vce1=a, vce2=b, ice1=i, ice2=j, io=i-j, udc=a+b)
            self.env.update({k+suffix: value for k, value in columns.items()})
        self.spec = dict(channels=[2, 1], reverse=['io'])
        self.mapping = permute(list(self.env), self.spec, 2)[0]

    def learn(self):
        return fit_ports(self.env, self.groups, 2, [self.mapping])

    def test_power_and_inversion(self):
        q = self.learn()
        self.assertEqual(q['pairs']['io'], [(1, 0, 2)])
        self.assertEqual(q['ranks'], [1, 1])
        self.assertEqual(q['W'], [[.5, .5]])
        self.assertFalse((np.array(q['C']) @ np.array(q['B']).T).any())
        x = self.env
        a, b = x['vce1_prev'], x['vce2_prev']
        i, j = x['ice1_prev'], x['ice2_prev']
        np.testing.assert_allclose(a*i+b*j, x['udc_prev']*(i+j)/2 - x['io_prev']*(b-a)/2,
                                   rtol=1e-12, atol=1e-14)
        v = np.column_stack((a, b))
        np.testing.assert_array_equal(directions(q, v), -directions(q, v[:, ::-1]))

    def test_ties_and_disagreement(self):
        info = dict(lines=['out'], pairs={'out': [(0, 1, 1), (2, 3, 1)]}, voltage=['a','b','c','d'])
        rows = np.array([[1, 1, 3, 1], [3, 1, 1, 2], [3, 1, 4, 1],
                         [2, 2, 0, -0.], [-1, 3, 0, 0], [-2, 3, 1, 4]], float)
        np.testing.assert_array_equal(directions(info, rows).ravel(), [0,0,1,0,0,-1])
        np.testing.assert_array_equal(directions(info, rows, skip_ties=True).ravel(),
                                      [1,0,1,0,-1,-1])

    def test_monotone_rounding_cannot_reverse(self):
        info = dict(lines=['out'], pairs={'out': [(0, 1, 1), (2, 3, 1)]}, voltage=list('abcd'))
        v = np.array(list(itertools.product([-1., -.99999999, -1.e-10, -0., 0., 1.e-9, .99999999, 1.], repeat=4)))
        for option in (True, False):
            raw = directions(info, v, skip_ties=option)
            for dtype in (np.float16, np.float32):
                coarse = directions(info, v.astype(dtype), skip_ties=option)
                self.assertFalse((raw*coarse < 0).any())

    def test_permutation_and_history_required(self):
        self.mapping['io_prev2'] = 'io_prev2'
        with self.assertRaises(ValueError):
            self.learn()
        self.mapping = permute(list(self.env), dict(channels=[2,1]), 2)[0]
        with self.assertRaises(ValueError):
            self.learn()

    def test_no_support(self):
        self.env['ice1_prev2'][self.groups == 1] = 0
        with self.assertRaises(ValueError):
            self.learn()

    def test_bad_columns_and_pairs(self):
        q = self.learn()
        for v in (np.array([[0., np.nan]]), np.array([[0, 1]]), np.zeros((2, 3))):
            with self.assertRaises(ValueError):
                directions(q, v)
        q['pairs']['io'][0] = (-1, 0, 2)
        with self.assertRaises(ValueError):
            directions(q, np.zeros((1, 2)))
        del self.env['io_prev2']
        with self.assertRaises(ValueError):
            self.learn()

    def test_cli_without_states(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            cfg = folder/'plan.json'
            cfg.write_text(json.dumps(dict(common=dict(symmetries=[self.spec]))))
            data = folder/'train.npz'
            np.savez(data, X=np.column_stack(list(self.env.values())),
                     names=np.array(list(self.env)), group=self.groups)
            dest = folder/'report.json'
            run(data, cfg, dest)
            contents = json.loads(dest.read_bytes())
            self.assertEqual(contents['model']['pairs']['io'], [[1, 0, 2]])
            self.assertEqual(sum(contents['counts']['_prev']['unanimous']['io'].values()), 160)
            with self.assertRaises(FileExistsError):
                run(data, cfg, dest)
