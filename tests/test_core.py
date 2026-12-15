import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from portswitch_sr.evolution import translate
from portswitch_sr.physics import Trace, evaluate, metrics, predict, replay, recursive_replay, terminals
from portswitch_sr.search import fit, permute, transform


def fixture():
    x = np.array([[0, 1, 1, -1, -2, 1, 0.], [1, 1, 1, 1, 0, 1, 0.],
                  [0, 0, 0, 0, 0, 2, 0.], [1, 1, 1, 2, 1, 0, 0.]]*50)
    return Trace(x,['G1','vce1_prev','vce1_prev2','ice1_prev','ice1_prev2','s1_prev','vfvd'],
                 np.array([[1],[2],[0],[2]]*50),['S1'],np.repeat([0,1],100))


class TestPhysicalGrammar(unittest.TestCase):
    def test_causality_and_encoding(self):
        d = fixture()
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/'data.npz'
            for key in ['ice1','s1','S1_TRUE','current_step_voltage', 'G1']:
                cols = d.names.copy()
                cols[0] = key
                np.savez(file,X=d.X,names=cols,y=np.where(d.y==2,1,-d.y),
                         channels=d.channels, group=d.group)
                if key != 'G1':
                    with self.assertRaises(ValueError):
                        Trace.read(file)
                else:
                    np.testing.assert_array_equal(Trace.read(file).y, d.y)

    def test_extrapolation_strict_crossing(self):
        d = fixture()
        env = dict(zip(d.names,d.X.T))
        env.update(ice1_prev=np.array([0.,1.,1.,1.]), ice1_prev2=np.array([2.,2.,3.,4.]))
        expr = next(e for e in terminals(d.names,1,qmin=1.)
                    if e[0]=='and' and e[1][0]=='neg' and 'ice1_prev' in str(e))
        np.testing.assert_array_equal(evaluate(expr,env), [0,0,0,1])

    def test_no_test_labels_in_fit(self):
        d = fixture()
        before, _ = fit(d, iterations=0)
        self.assertEqual(replay(before,d)['s_errors'], 0)
        self.assertEqual(recursive_replay(before,d)['s_errors'], 0)
        copy = json.loads(json.dumps(before))
        np.testing.assert_array_equal(predict(copy,d.X),d.y)
        self.assertEqual(before["channels"],['S1'])
        self.assertFalse(np.any((predict(copy,d.X)[:,0]==2) & (d.X[:,0]==0)))

    def test_recursive_reset(self):
        d = fixture()
        d.X[100,5] = 2
        model = dict(inputs=d.names, channels=d.channels,rules=['s1_prev'])
        simulated = np.repeat([1,2],100).reshape(-1,1)
        self.assertEqual(recursive_replay(model,d)['s_errors'],metrics(d.y,simulated)['s_errors'])
        self.assertNotEqual(replay(model,d)['s_errors'],metrics(d.y,simulated)['s_errors'])

    def test_symmetry(self):
        names = ['G1','G2','ice1_prev2','ice2_prev2','s1_prev','s2_prev']
        mapping, order = permute(names, {'channels':[2,1]}, 2)
        self.assertEqual(order,[2,1])
        self.assertEqual(transform(('and',('neg','ice1_prev2'),('pos','G2')),mapping),
                         ('and',('neg','ice2_prev2'),('pos','G1')))
        with self.assertRaises(ValueError):
            permute(names,{'channels':[2,2]},2)

    def test_equation_reader(self):
        self.assertEqual(translate('psand(z0,psnot(z1))',dict(z0='a',z1='b')),
                         ('and','a',('not','b')))
        for bad in ('unknown(z0)','z0()','z0.attr','open("anything")','z0 / 5'):
            with self.assertRaises(ValueError):
                translate(bad,{'z0':'x'})

    def test_absent_gate_only_allows_diode(self):
        d = fixture()
        d = Trace(d.X[:,1:],d.names[1:],np.minimum(d.y,1),d.channels,d.group)
        model, _ = fit(d,iterations=0)
        self.assertLessEqual(predict(model,d.X).max(),1)
        self.assertEqual(replay(model,d)['gate_violations'],0)
