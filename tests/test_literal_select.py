"""Scalar constant-choice rewrite tests."""
import math
import unittest
from portswitch_sr.export import _graph
from portswitch_sr.literal_select import fold_select


def sample(rules, bindings=()):
    return dict(format='portswitch-sr/2', inputs=['portfold_3','q','x'],
                channels=['Y'+str(i) for i in range(len(rules))],
                bindings=list(bindings), rules=rules)


class LiteralSelectTests(unittest.TestCase):
    def test_zero_and_subnormal(self):
        m = sample([['mul', -0.5, ['where','q',0.0,5e-324]]])
        r, proof = fold_select(m)
        self.assertEqual(len(proof), 1)
        self.assertEqual([p[-1] for p in proof[0]['products']], [(-0.0).hex()]*2)
        nodes, out = _graph(r)
        self.assertEqual(nodes[nodes[out[0]][2]], ('literal','-0.0'))

    def test_left_right_and_binding(self):
        for op in ('sub','add','mul'):
            for left in (False,True):
                leaf = ['where','q',0.1,['where','x',0.2,0.3]]
                arg = [0.7,'choice'] if left else ['choice',0.7]
                m = sample([[op,*arg]], [['choice',leaf]])
                r, proof = fold_select(m)
                self.assertEqual(len(proof),1)
                for x,y in zip((0.1,0.2,0.3),proof[0]['products']):
                    a,b=(.7,x) if left else (x,.7)
                    v={'add':a+b,'sub':a-b,'mul':a*b}[op]
                    self.assertEqual(y[-1],v.hex())
                self.assertEqual(fold_select(r)[1],[])

    def test_nonfinite_or_shared(self):
        m = sample([['mul',['where','x',1e308,1.0],2.0]])
        self.assertIs(fold_select(m)[0],m)
        m = sample([['mul','s',2.0],'s'],[['s',['where','q',1.,-1.]]])
        self.assertIs(fold_select(m)[0],m)
        m = sample([['mul',['where','q','x',1.],2.]])
        self.assertIs(fold_select(m)[0],m)

    def test_inverse_and_reserved(self):
        m = sample([['mul',2.,['where','portfold_3',2.,1.]]],
                   [['must_check',['inv','x']]])
        r, cert = fold_select(m)
        self.assertTrue(cert)
        nodes,_ = _graph(r)
        self.assertEqual(sum(t[0]=='inv' for t in nodes),1)
        self.assertFalse(set(m['inputs']) & {k for k,_ in r['bindings']})

    def test_round_even(self):
        m=sample([['add',1.,['where','q',2.**-53,3*2.**-53]]])
        _, proof=fold_select(m)
        self.assertEqual([t[-1] for t in proof[0]['products']],
                         [(1.).hex(),(1.+2.**-51).hex()])


if __name__=='__main__':
    unittest.main()
