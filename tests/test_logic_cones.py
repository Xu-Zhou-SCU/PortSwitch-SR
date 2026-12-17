"""Output-level tests of the local truth-table pass using independent scalar semantics."""
import copy
import itertools
import math
import operator
import random
import struct
import unittest

from portswitch_sr.export import _graph
from portswitch_sr.logic_cones import reduce_cones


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


class LogicCones(unittest.TestCase):
    def check(self, m, rows, **kwargs):
        snapshot = copy.deepcopy(m)
        trial = reduce_cones(m, **kwargs)
        self.assertEqual(m, snapshot)
        self.assertLessEqual(count(trial), count(m))
        lhs, rhs = machine(m), machine(trial)
        for row in rows:
            self.assertEqual(lhs(row), rhs(row), row)
        return trial

    def test_boolean_comparison(self):
        p, q = ["pos", "x"], ["neg", "y"]
        for order in ([p, ["not", q]], [["not", q], p]):
            m = model(["and", *order])
            trial = self.check(m, itertools.product(EDGE, EDGE, [0.]), selectors=False)
            self.assertEqual(count(trial), count(m) - 1)
            self.assertIn("gt", [op for op, *_ in _graph(trial)[0]])
            self.assertNotIn("where", [op for op, *_ in _graph(trial)[0]])

    def test_selector_and_repeated_predicate(self):
        p, q, r = (["pos", c] for c in "xyz")
        m = model(["or", ["and", p, q], ["and", ["not", p], r]])
        trial = self.check(m, itertools.product((0., 1.), repeat=3))
        self.assertLess(count(trial), count(m))
        self.assertIn("where", [op for op, *_ in _graph(trial)[0]])
        m = model(["and", p, ["or", ["not", p], q]])
        self.assertLess(count(self.check(m, itertools.product(EDGE, EDGE, [0.]))), count(m))

    def test_state_product(self):
        p, q = ["pos", "x"], ["signbit", "y"]
        for a, b in [(p, p), (p, ["and", p, q]), (["and", p, q], p),
                     (p, ["not", p]), (["or", p, q], p)]:
            for left, right in ((a, ["add", b, 1.]), (["add", 1., b], a)):
                m = model(["mul", left, right])
                trial = self.check(m, itertools.product(EDGE, EDGE, [0.]))
                self.assertLess(count(trial), count(m))
        # The conjunction is not implied by an independent predicate.
        m = model(["mul", p, ["add", 1., q]])
        self.check(m, itertools.product(EDGE, EDGE, [0.]))

    def test_numeric_not_and_negative_zero(self):
        p = ["not", ["pos", "x"]]
        overflow = ["mul", "x", 2.]
        nan = ["sub", overflow, overflow]
        m = model(["not", nan], ["not", ["not", nan]],
                  ["and", ["not", nan], ["pos", "z"]],
                  ["where", p, +0., -0.], ["signbit", ["where", p, -0., +0.]],
                  ["mul", -0., ["add", 1., ["pos", "x"]]],
                  ["and", "y", ["not", ["neg", "z"]]],
                  ["where", ["not", nan], -0., +0.])
        self.check(m, itertools.product(EDGE, repeat=3))

    def test_checked_inverse_survives_absorption(self):
        m = model(["or", 1., ["pos", ["inv", "z"]]],
                  ["and", ["pos", "x"], 0.],
                  bindings=[["unused", ["inv", "x"]], ["other", ["inv", "y"]]])
        trial = self.check(m, itertools.product(EDGE, repeat=3))
        self.assertEqual(sum(n[0] == "inv" for n in _graph(trial)[0]), 3)

    def test_random_logic_and_mixed_nodes(self):
        rng = random.Random(82417)
        for attempt in range(90):
            bindings = [["a", ["pos", "x"]], ["b", ["signbit", "y"]], ["c", ["gt", "z", .5]]]
            pool = ["a", "b", "c", 0., 1.]
            ops = ["not", "where", "gt", "or", "and", "and", "or"]
            if attempt % 2:
                ops += ["abs", "sub", "mul", "add", "neg", "pos"]
                pool += ["x", "y", "z", -0., .5, 2.]
            for i in range(24):
                name = "q" + str(i)
                op = rng.choice(ops)
                arity = 3 if op == "where" else 1 if op in ("not", "abs", "neg", "pos") else 2
                bindings.append([name, [op, *rng.choices(pool, k=arity)]])
                pool.append(name)
            m = model(*pool[-6:], bindings=bindings)
            rows = list(itertools.product((-1., 1.), repeat=3))
            rows.extend(rng.choices(EDGE, k=3) for _ in range(20))
            self.check(m, rows, levels=5, selectors=bool(attempt % 3))

    def test_state_encoding_accepts_only_proven_predicates(self):
        from portswitch_sr.compact import _kernel
        p, q = ["pos", "x"], ["neg", "y"]
        for rule in (["mul", ["add", p, 1.], q], ["add", p, q]):
            src, _ = _kernel(model(rule), coded=True)
            self.assertIn("const int v", src)
            self.assertNotIn(" != 2) return 1", src)
        for rule in (["mul", ["add", 2., p], q], ["add", p, "y"],
                     ["mul", "x", ["add", 1., q]]):
            src, _ = _kernel(model(rule), coded=True)
            self.assertIn(" != 2) return 1", src)

    def test_resource_limits(self):
        m = model(["and", ["pos", "x"], ["not", ["pos", "y"]]])
        self.assertIs(reduce_cones(m, max_work=0), m)
        for opts in ({"levels": 1}, {"levels": 6}, {"max_work": -1}):
            with self.assertRaises(ValueError):
                reduce_cones(m, **opts)
        with self.assertRaises(TypeError):
            reduce_cones(m, selectors=1)
        nested = ["pos", "x"]
        for _ in range(23):
            nested = ["and", nested, nested]
        large = model(nested)
        self.assertIs(reduce_cones(large), large)


if __name__ == "__main__":
    unittest.main()
