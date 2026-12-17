"""Structural tests for the role audit, independent of any trained model."""
import copy
import itertools
import math
import struct
import unittest

from portswitch_sr.role_templates import role_templates


def example(a, b):
    return dict(inputs=["G1", "G2", "io_prev", "io_prev2"],
                channels=["S1", "S2"], rules=[a, b])


ID = {"channels": [1, 2]}
DUAL = {"channels": [2, 1], "reverse": ["io"]}
ROLES = [ID, DUAL]


class RoleTemplates(unittest.TestCase):
    def test_reciprocal_occurrences_are_counted_once(self):
        m = example(["and", ["pos", "G1"], ["pos", "G2"]],
                    ["and", ["pos", "G2"], ["pos", "G1"]])
        before = copy.deepcopy(m)
        report = role_templates(m, ROLES)
        self.assertEqual(report["operators"], 4)
        self.assertEqual(report["role_references"], 2)
        self.assertEqual(len(report["whole"]), 2)
        self.assertEqual(report["template_count"], 2)
        self.assertEqual(m, before)
        relaxed = role_templates(m, ROLES, commute=True)
        self.assertEqual(relaxed["same_role_duplicates"], 1)
        self.assertEqual(relaxed["role_references"], 1)

    def test_partial_but_not_full(self):
        m = example(["add", ["pos", "G1"], +0.0],
                    ["add", ["pos", "G2"], -0.0])
        r = role_templates(m, ROLES, commute=True, polarity=True)
        self.assertEqual(r["role_references"], 1)
        self.assertEqual(r["whole"], [])
        for order in (ROLES, ROLES[::-1]):
            self.assertEqual(role_templates(m, order)["role_references"], 1)

    def test_signed_input_and_both_histories(self):
        for name in ("io_prev", "io_prev2"):
            m = example(["signbit", name], ["signbit", ["mul", -1., name]])
            r = role_templates(m, ROLES)
            self.assertEqual(r["signed_adapters"], 1)
            self.assertEqual(len(r["whole"]), 2)
            m = example(["pos", name], ["neg", name])
            self.assertFalse(role_templates(m, ROLES)["whole"])
            self.assertEqual(len(role_templates(m, ROLES, polarity=True)["whole"]), 2)
            m = example(["signbit", name], ["neg", name])
            self.assertFalse(role_templates(m, ROLES, polarity=True)["whole"])

    def test_subtraction_and_signed_zero(self):
        m = example(["sub", "io_prev", "io_prev2"],
                    ["sub", "io_prev2", "io_prev"])
        self.assertFalse(role_templates(m, ROLES, commute=True)["whole"])
        self.assertEqual(len(role_templates(m, ROLES, polarity=True)["whole"]), 2)
        edge = (-1.79e308, -5e-324, -0., +0., 5e-324, 1.79e308)
        for x, y in itertools.product(edge, repeat=2):
            self.assertEqual(struct.pack(">d", (-x)-(-y)), struct.pack(">d", y-x))
            self.assertEqual((-x) > (-y), y > x)
            self.assertEqual((-x) > 0, x < 0)
            self.assertEqual(math.copysign(1., -x), -math.copysign(1., x))

    def test_reject_bad_groups(self):
        m = example(0., 1.)
        for roles in ([DUAL], [ID, ID], [ID, {"channels": [2, 2]}],
                      [ID, {"channels": [2, 1], "reverse": ["G1"]}]):
            with self.assertRaises(ValueError):
                role_templates(m, roles)
        m = dict(inputs=["G1", "G2", "G3"], channels=["A", "B", "C"],
                 rules=[0, 1, 2])
        with self.assertRaises(ValueError):
            role_templates(m, [{"channels": [1, 2, 3]}, {"channels": [2, 3, 1]}])


if __name__ == "__main__":
    unittest.main()
