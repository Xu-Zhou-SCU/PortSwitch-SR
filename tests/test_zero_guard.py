"""Signed-zero rewrites must preserve states and all observed sign bits."""
import json
from pathlib import Path
import unittest

import numpy as np

from portswitch_sr.export import _graph
from portswitch_sr.physics import evaluate, op, predict
from portswitch_sr.simplify import simplify
from portswitch_sr.zero_guard import rewrite_zero, validate_zero


def zero(name, minus):
    bit = op('signbit', name)
    return op('and', op('not', op('pos', op('abs', name))),
              bit if minus else op('not', bit))


class ZeroGuardTests(unittest.TestCase):
    def setUp(self):
        tiny = np.nextafter(0., 1.)
        high = np.finfo(float).max
        row = [-high, -1., -tiny, -0., 0., tiny, 1., high]
        self.env = dict(i=np.repeat(row, len(row)), u=np.tile(row, len(row)))

    def compare(self, expr):
        expected = np.asarray(evaluate(expr, self.env))
        for mode in ('ray', 'split'):
            changed = rewrite_zero(expr, ['i', 'u'], mode)
            self.assertNotEqual(changed, expr)
            actual = evaluate(changed, self.env)
            np.testing.assert_array_equal(np.asarray(actual).view(np.uint64),
                                          expected.view(np.uint64))

    def test_rays(self):
        for sign in (True, False):
            self.compare(op('where', zero('i', sign), 'u', 'i'))

    def test_guard_order_and_opposite_current(self):
        a = op('and', zero('i', True), zero('u', False))
        b = op('and', zero('i', False), op('neg', 'u'))
        c = op('and', zero('i', True), op('not', op('neg', 'u')))
        self.compare(op('where', a, -0., op('where', b, 'u', op('where', c, 1., 'i'))))

    def test_expressions_and_unknown_polarity_fall_back(self):
        for name in ('memory', op('sub', 'i', 'u')):
            expr = op('where', zero(name, True), 0., name)
            self.assertIs(rewrite_zero(expr, ['i', 'u'], 'ray'), expr)
        for cond in (op('pos', 'i'), op('and', zero('i', True), zero('i', False))):
            expr = op('where', cond, 2., op('where', zero('i', False), 'u', 'i'))
            self.assertIs(rewrite_zero(expr, ['i', 'u'], 'split'), expr)
        with self.assertRaises(ValueError):
            validate_zero('ray', 'off')
        with self.assertRaises(ValueError):
            validate_zero('auto', 'midpoint')
        with self.assertRaises(ValueError):
            rewrite_zero(expr, ['i'], 'bad')

    def test_checked_inverses_remain_eager(self):
        e = op('where', zero('i', True), op('inv', 'u'), 'i')
        for mode in ('split', 'ray'):
            with self.assertRaises(ValueError):
                evaluate(rewrite_zero(e, ['i', 'u'], mode), dict(i=2., u=0.))

    def test_compilation_is_independent_of_role_names(self):
        e = op('where', zero('i', True), 'u', 'i')
        m = dict(format='portswitch-sr/2', inputs=['i', 'u'], channels=['output'],
                 bindings=[['v', e]], rules=[['signbit', 'v']])
        x = np.column_stack([self.env['i'], self.env['u']])
        smaller = simplify(m)
        self.assertLess(len(_graph(smaller)[0]), len(_graph(m)[0]))
        np.testing.assert_array_equal(predict(smaller, x), predict(m, x))

    def test_all_bundled_histories_at_numeric_boundaries(self):
        folder = Path(__file__).resolve().parents[1]/'desktop'/'models17'
        for model in sorted(folder.glob('*.json')):
            original = json.loads(model.read_bytes())
            for _, expr in original['bindings']:
                if expr[0] != 'where' or rewrite_zero(expr, original['inputs'], 'ray') is expr:
                    continue
                rng = np.random.default_rng(211)
                env = {name: rng.choice(self.env['i'], 256) for name in original['inputs']}
                with np.errstate(over='ignore', invalid='ignore'):
                    raw = evaluate(expr, env).view(np.uint64)
                    for mode in ('ray', 'split'):
                        trial = rewrite_zero(expr, original['inputs'], mode)
                        np.testing.assert_array_equal(evaluate(trial, env).view(np.uint64), raw)
