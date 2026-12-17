"""Output-level tests of the Boolean pass using independent scalar semantics."""
import copy
import itertools
import math
import operator
import random
import struct
import unittest

from portswitch_sr.export import _graph
from portswitch_sr.boolean_reuse import reuse_booleans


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


class BooleanReuse(unittest.TestCase):
    def check(self, m, rows):
        snapshot = copy.deepcopy(m)
        reduced = reuse_booleans(m)
        self.assertEqual(snapshot, m)
        a, b = machine(m), machine(reduced)
        for row in rows:
            self.assertEqual(a(row), b(row), row)
        return reduced

    def test_common_contexts_and_duplicate_names(self):
        x, y, z = (["pos", n] for n in "xyz")
        m = model(["and", ["or", x, y], ["or", x, z]],
                  ["or", ["not", y], ["not", z]],
                  ["or", z, y], ["or", y, z])
        m["channels"][0] = "factor_0"
        out = self.check(m, itertools.product((0., 1.), repeat=3))
        self.assertLess(len(_graph(out)[0]), len(_graph(m)[0]))
        self.assertNotIn("factor_0", dict(out["bindings"]))

    def test_ties_and_unordered(self):
        a, b = ["gt", "x", "y"], ["gt", "y", "x"]
        c, d = ["pos", "z"], ["neg", "z"]
        rules = []
        for left, right in ((a, b), (c, d)):
            for u, v, op in itertools.product((0, 1), (0, 1), ("and", "or")):
                rules.append([op, ["not", left] if u else left,
                              ["not", right] if v else right])
        self.check(model(*rules), itertools.product(EDGE + (float("nan"),), repeat=3))

    def test_numeric_inputs_and_signed_zero(self):
        # A finite input may overflow internally. Numeric NOT compares <= .5.
        overflow = ["mul", "x", 2.]
        unordered = ["sub", overflow, overflow]
        m = model(["not", ["not", unordered]], ["not", unordered],
                  ["and", "x", "x"], ["or", "y", "y"], ["not", ["not", "z"]],
                  ["where", "x", -0., +0.], ["signbit", ["where", "x", -0., +0.]],
                  ["signbit", ["and", -0., -0.]], ["neg", -0.], ["signbit", -0.],
                  ["and", ["pos", "x"], ["pos", "x"]])
        self.check(m, itertools.product(EDGE, repeat=3))

    def test_unreachable_inverses_still_checked(self):
        m = model(["and", ["pos", "x"], 0.],
                  ["or", 1., ["pos", ["inv", "z"]]],
                  bindings=[["left", ["inv", "x"]], ["right", ["inv", "y"]]])
        reduced = self.check(m, itertools.product(EDGE, repeat=3))
        self.assertEqual(sum(q[0] == "inv" for q in _graph(reduced)[0]), 3)

    def test_limits(self):
        m = model(["pos", "x"])
        for key in ("max_nodes", "max_depth", "max_work"):
            self.assertIs(reuse_booleans(m, **{key: 0}), m)
            with self.assertRaises(ValueError):
                reuse_booleans(m, **{key: -1})
        chain = [["q0", ["pos", "x"]]]
        for i in range(1, 250):
            chain.append(["q" + str(i), ["not", "q" + str(i - 1)]])
        deep = model("q249", bindings=chain)
        self.assertIs(reuse_booleans(deep), deep)
        nested = ["pos", "x"]
        for _ in range(25):
            nested = ["and", nested, nested]
        large = model(nested)
        self.assertIs(reuse_booleans(large), large)

    def test_mixed_random_circuits(self):
        rng = random.Random(104729)
        for _ in range(60):
            pool = ["x", "y", "z", -0., +0., 1., .5, 2.]
            bindings = []
            for j in range(38):
                op = rng.choice(("and", "and", "or", "or", "gt", "neg", "pos",
                                 "not", "abs", "where", "signbit", "add", "sub", "mul"))
                arity = 3 if op == "where" else 1 if op in (
                    "neg", "pos", "not", "abs", "signbit") else 2
                name = "n" + str(j)
                bindings.append([name, [op, *rng.choices(pool, k=arity)]])
                pool.append(name)
            m = model(*pool[-6:], bindings=bindings)
            self.check(m, [rng.choices(EDGE, k=3) for _ in range(24)])


if __name__ == "__main__":
    unittest.main()
