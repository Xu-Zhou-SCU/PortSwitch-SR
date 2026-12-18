"""Output-level tests of the Boolean branch specialization using independent scalar semantics."""
import copy
import itertools
import math
import operator
import random
import struct
import unittest

from portswitch_sr.export import _graph
from portswitch_sr.branch_facts import restrict_branches


def model(*rules, bindings=()):
    return dict(format="portswitch-sr/2", inputs=["x", "y", "z"],
                channels=["S" + str(k) for k in range(len(rules))],
                bindings=list(bindings), rules=list(rules))


def machine(m):
    # Preserve raw bits so that a -0.0 mistaken for false is detectable.
    nodes, outputs = _graph(m)
    def step(row):
        values = []
        for op, *args in nodes:
            if op == "literal":
                v = float(args[0])
            elif op == "input":
                v = row[args[0]]
            else:
                a, *rest = [values[j] for j in args]
                if op in ("add", "sub", "mul"):
                    v = getattr(operator, op)(a, rest[0])
                elif op == "where":
                    v = rest[0] if a > .5 else rest[1]
                elif op == "abs":
                    v = abs(a)
                elif op == "inv":
                    if not math.isfinite(a) or a <= 0:
                        return "invalid denominator"
                    v = 1.0 / a
                elif op == "not":
                    v = a <= .5
                elif op == "signbit":
                    v = math.copysign(1.0, a) < 0
                elif op == "and":
                    v = a > .5 and rest[0] > .5
                elif op == "or":
                    v = a > .5 or rest[0] > .5
                elif op == "pos":
                    v = a > 0
                elif op == "neg":
                    v = a < 0
                elif op == "gt":
                    v = a > rest[0]
                else:
                    raise ValueError(op)
            values.append(float(v))
        return tuple(struct.pack(">d", values[j]) for j in outputs)
    return step


EDGE = (-1.0, -5e-324, -0.0, 0.0, 5e-324, .5,
        math.nextafter(.5, 1), 1., 2., 1.79e308)


def count(m):
    return sum(n[0] not in ("input", "literal") for n in _graph(m)[0])


class BranchFacts(unittest.TestCase):
    def same(self,m,rows):
        old=copy.deepcopy(m)
        result=restrict_branches(m)
        self.assertEqual(old,m)
        self.assertLessEqual(count(result),count(m))
        f,g=machine(m),machine(result)
        for row in rows:
            self.assertEqual(f(row),g(row),row)
        return result

    def test_threshold_order_and_unordered(self):
        a=["gt","x",2.]
        b=["gt","x",1.]
        c=["gt",1.,"x"]
        p=["pos","y"]
        m=model(["and",a,["or",b,p]],["or",b,["and",a,p]],
                ["and",a,c],["or",a,c],["gt",a,b])
        edge=EDGE+(float("nan"),float("inf"),-float("inf"))
        trial=self.same(m,itertools.product(edge,edge,[0.]))
        self.assertLess(count(trial),count(m))

    def test_signed_zeros_and_branch_selection(self):
        p=["pos","x"]
        b=["signbit","x"]
        m=model(["where",p,["where",b,-0.,0.],["where",b,"y","z"]],
                ["or",["neg","x"],b],["and",b,p],
                ["gt",["neg","x"],["pos",["abs","x"]]])
        trial=self.same(m,itertools.product(EDGE,repeat=3))
        self.assertLess(count(trial),count(m))

    def test_one_sided_witness_only(self):
        # Changing both sides under each other's precondition is unsound.
        p,q,r=(["pos",name] for name in "xyz")
        m=model(["and",["or",p,q],["or",p,["not",q]]],
                ["and",p,["or",p,r]],["or",p,["and",p,r]],
                ["gt",["and",r,p],["or",p,q]])
        self.same(m,itertools.product((0.,1.),repeat=3))

    def test_inverse_and_numeric_not(self):
        p=["pos","x"]
        v=["mul","x",2.]
        nan=["sub",v,v]
        m=model(["where",p,["not",nan],["not","z"]],
                ["and",p,["or",p,["pos",["inv","y"]]]],
                bindings=[["latent",["inv","z"]]])
        trial=self.same(m,itertools.product(EDGE,repeat=3))
        self.assertEqual(sum(t[0]=="inv" for t in _graph(trial)[0]),2)

    def test_mixed_circuits(self):
        gen=random.Random(9912)
        for i in range(80):
            pool=["x","y","z",0.,-0.,.5,1.,2.]
            b=[]
            for j in range(38):
                op=gen.choice(["pos","neg","and","or","or","signbit","gt","not","add","abs","where"])
                size=3 if op=="where" else 1 if op in ("abs","signbit","not","pos","neg") else 2
                name="a"+str(j)
                b.append([name,[op,*gen.choices(pool,k=size)]])
                pool.append(name)
            m=model(*pool[-7:],bindings=b)
            self.same(m,[gen.choices(EDGE,k=3) for _ in range(22)])

    def test_limits(self):
        m=model(["and",["pos","x"],["neg","x"]])
        self.assertIs(restrict_branches(m,max_work=0),m)
        with self.assertRaises(ValueError):
            restrict_branches(m,max_work=-1)


if __name__=="__main__":
    unittest.main()
