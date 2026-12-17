"""Behavioral tests for purely structural simplification. No training data required."""
from copy import deepcopy
from itertools import product
import json
import math
import unittest

import numpy as np

from portswitch_sr.export import _graph, _python
from portswitch_sr.physics import predict
from portswitch_sr.simplify import simplify


def make_model(*rules):
    return dict(format='portswitch-sr/2', inputs=['x', 'y', 'z'],
                channels=[f'S{k+1}' for k in range(len(rules))],
                bindings=[], rules=list(rules), state_codes={'off': 0, 'on': 1})


def step(model):
    namespace = {}
    exec(_python(len(model['inputs']), *_graph(model)), namespace)
    return namespace['step']


VALUES = (-1., -.5, math.nextafter(0., -1.), -0., 0., math.nextafter(0., 1.),
          math.nextafter(.5, 0.), .5, math.nextafter(.5, 1.), 1., 2.)
ROWS = np.asarray(list(product(VALUES, repeat=3)))


class TestSimplify(unittest.TestCase):
    def equivalent(self, model, rows=ROWS, smaller=False):
        before = deepcopy(model)
        result = simplify(model)
        self.assertIsNot(model, result)
        self.assertEqual(before, model)
        result = json.loads(json.dumps(result, allow_nan=False))
        for key in ('inputs', 'channels', 'state_codes'):
            self.assertEqual(model[key], result[key])
        self.assertLessEqual(len(_graph(result)[0]), len(_graph(model)[0]))
        if smaller:
            self.assertLess(len(_graph(result)[0]), len(_graph(model)[0]))
        with np.errstate(all='ignore'):
            expected = predict(model, rows)
            np.testing.assert_array_equal(predict(result, rows), expected)
        run = step(result)
        actual = np.asarray([run(x) for x in rows])
        np.testing.assert_array_equal(actual, expected)
        return result

    def test_absorption_factoring_and_duality(self):
        p, q, r = ['pos', 'x'], ['neg', 'y'], ['signbit', 'z']
        for op, dual in [('or', 'and'), ('and', 'or')]:
            model = make_model([op, p, [dual, p, q]],
                               [op, [dual, p, r], [dual, q, r]],
                               [dual, ['not', ['not', p]], ['not', p]],
                               [op, q, ['not', q]])
            self.equivalent(model, smaller=True)

    def test_strict_intervals_at_equal_and_adjacent_endpoints(self):
        a, b = ['gt', 'x', .5], ['gt', .5, 'x']
        c = ['gt', 'x', math.nextafter(.5, 1.)]
        d = ['gt', 'y', 'z']
        self.equivalent(make_model(['and', a, b], ['or', a, b], ['and', a, c],
                                   ['or', a, c], ['and', ['not', a], c],
                                   ['and', d, ['gt', 'z', 'y']],
                                   ['or', ['pos', 'x'], ['neg', 'x']],
                                   ['and', ['pos', 'x'], ['pos', ['abs', 'x']]]),
                        smaller=True)

    def test_numeric_truth_is_not_identity(self):
        self.equivalent(make_model(['and', 'x', 'x'], ['or', 'y', 0.],
                                   ['not', ['not', 'z']], ['gt', 'x', 'x'],
                                   ['where', 'y', 1., 0.],
                                   ['where', ['gt', 'x', 'z'], ['neg', 'z'], ['pos', 'x']]))

    def test_signed_zero_is_visible_through_nested_arithmetic(self):
        direct = ['signbit', ['add', 'x', 0.]]
        branch = ['signbit', ['where', ['neg', 'z'], -0., 0.]]
        indirect = ['signbit', ['mul', ['add', 0., 'y'], -1.]]
        self.equivalent(make_model(direct, branch, indirect, ['signbit', -0.],
                                   ['signbit', 0.], ['signbit', ['where', 'x', -0., 0.]]),
                        smaller=True)

    def test_nan_from_finite_operands_and_non_associative_sums(self):
        overflow = ['mul', 'x', 1e308]
        nan = ['sub', overflow, overflow]
        large = np.array([[1e308, -1e308, 1.], [-1e308, 1e308, -1.],
                          [.5, .5, .5], [1., 0., -0.]])
        result = self.equivalent(make_model(
            ['or', nan, ['not', nan]], ['not', ['not', nan]],
            ['pos', ['sub', 'x', 'y']],
            ['pos', ['add', ['add', 'x', 'y'], 'z']],
            ['pos', ['add', 'x', ['add', 'y', 'z']]]), large)
        with np.errstate(all='ignore'):
            # not is <= 0.5. Both NaN > 0.5 and NaN <= 0.5 are false.
            self.assertEqual(predict(result, large)[0].tolist(), [0, 1, 1, 1, 0])

    def test_inverse_guard_survives_dead_branches_and_unused_bindings(self):
        model = make_model(['and', 0., ['pos', ['inv', 'x']]],
                           ['where', 1., 1., ['inv', 'y']])
        model['bindings'] = [['guard', ['inv', 'z']]]
        reduced = simplify(model)
        for checked in (model, reduced):
            invoke = step(checked)
            self.assertEqual(invoke((1., 1., 1.)), [0, 1])
            for variable, bad in product(range(3), (-1., 0., -0.)):
                values = [1., 1., 1.]
                values[variable] = bad
                with self.assertRaises(ValueError):
                    predict(checked, np.asarray([values]))
                with self.assertRaises(ValueError):
                    invoke(values)

    def test_bindings_cannot_shadow_schema_names(self):
        model = make_model(['and', 'shared', ['or', 'shared', ['pos', 'z']]],
                           ['not', 'shared'])
        model['inputs'] = ['logic_0', 'y', 'z']
        model['channels'][0] = 'logic_0x'
        model['bindings'] = [['shared', ['gt', 'logic_0', 'y']]]
        self.equivalent(model, smaller=True)

    def test_bad_reference_is_not_hidden_by_folding(self):
        with self.assertRaises(ValueError):
            simplify(make_model(['or', 1., ['pos', 'unbound']]))


if __name__ == '__main__':
    unittest.main()
