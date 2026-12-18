"""Output-level tests of the shared strict comparisons using independent scalar semantics."""
import copy
import itertools
import math
import operator
import random
import struct
import unittest

from portswitch_sr.export import _graph
from portswitch_sr.signed_orders import share_polarity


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


class SignedOrders(unittest.TestCase):
    def check(self, m, rows, **options):
        old = copy.deepcopy(m)
        new = share_polarity(m, **options)
        self.assertEqual(old, m)
        self.assertLessEqual(count(new), count(m))
        reference, candidate = machine(m), machine(new)
        for row in rows:
            self.assertEqual(reference(row), candidate(row), row)
        return new

    def test_crossed_pairs_with_ties_and_unordered_inputs(self):
        edge = EDGE + (math.inf, -math.inf, math.nan)
        forms = [lambda x: ["sub", 0., x], lambda x: ["sub", -0., x],
                 lambda x: ["mul", -1., x], lambda x: ["mul", x, -1.]]
        for f in forms:
            m = model(["gt", f("x"), "z"], ["gt", f("y"), "z"],
                      ["gt", "x", f("z")], ["gt", f("x"), f("y")],
                      ["gt", f(f("x")), f("y")],
                      ["neg", f(f("x"))], ["pos", f("y")])
            result = self.check(m, itertools.product(edge, repeat=3))
            self.assertLess(count(result), count(m))

    def test_signed_zero_values_do_not_escape(self):
        neg = ["sub", -0., "x"]
        m = model(["signbit", neg], neg,
                  ["signbit", ["mul", -1., "x"]],
                  ["gt", neg, 1.], ["gt", -0., neg],
                  ["gt", ["sub", 0., "y"], 1.], ["neg", ["sub", 0., "z"]])
        self.check(m, itertools.product(EDGE, repeat=3))

    def test_exact_boolean_difference_only(self):
        p, q = ["pos", "x"], ["signbit", "y"]
        m = model(["pos", ["abs", ["sub", p, q]]],
                  ["pos", ["abs", ["sub", "x", "y"]]],
                  ["neg", ["abs", ["sub", p, q]]])
        new = self.check(m, itertools.product(EDGE, EDGE, [0.]))
        self.assertLess(count(new), count(m))
        self.assertIs(share_polarity(m, xor=False), m)

    def test_denominators_and_nonfinite_intermediates(self):
        nan = ["sub", ["mul", "x", 2.], ["mul", "x", 2.]]
        m = model(["gt", ["sub", 0., nan], 0.],
                  ["pos", ["sub", 0., ["inv", "z"]]],
                  bindings=[["invb", ["inv", "y"]]])
        new = self.check(m, itertools.product(EDGE, repeat=3))
        self.assertEqual(sum(n[0] == "inv" for n in _graph(new)[0]), 2)

    def test_random_signed_graphs(self):
        rng = random.Random(21413)
        for _ in range(45):
            pool = ["x", "y", "z", -1., +0., -0., .5, 1., 2.]
            bindings = []
            for j in range(35):
                op = rng.choice(["sub", "mul", "gt", "pos", "neg", "signbit",
                                 "abs", "where", "not", "or", "and", "add"])
                length = 3 if op == "where" else 1 if op in (
                    "abs", "pos", "neg", "not", "signbit") else 2
                expr = [op, *rng.choices(pool, k=length)]
                if rng.random() < .35:
                    expr = ["sub", rng.choice([0., -0.]), expr]
                name = "v" + str(j)
                bindings.append([name, expr])
                pool.append(name)
            m = model(*pool[-6:], bindings=bindings)
            self.check(m, [rng.choices(EDGE, k=3) for _ in range(30)])

    def test_limits_and_existing_names(self):
        m = model(["gt", ["sub", 0., "x"], -1.])
        m["inputs"] = tuple(m["inputs"])
        m["channels"] = ["order_0"]
        self.assertIs(share_polarity(m, max_work=0), m)
        self.assertNotIn("order_0", dict(share_polarity(m)["bindings"]))
        with self.assertRaises(ValueError):
            share_polarity(m, max_work=-1)


if __name__ == "__main__":
    unittest.main()
