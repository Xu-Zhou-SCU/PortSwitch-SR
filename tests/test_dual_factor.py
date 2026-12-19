import itertools
import unittest

import numpy as np

from portswitch_sr.dual_factor import dual_factor, polish, polished_kernel
from portswitch_sr.export import _graph
from portswitch_sr.physics import predict
from portswitch_sr.simplify import simplify


def model(*rules):
    return dict(inputs=list('abcdef'), channels=[f'S{j+1}' for j in range(len(rules))],
                rules=list(rules))


def size(m):
    return sum(node[0] not in ('literal', 'input') for node in _graph(m)[0])


class DualFactorTests(unittest.TestCase):
    def check(self, m, rows, *, strict=True):
        with np.errstate(all='ignore'):
            reference = predict(m, rows)
            for fn in (dual_factor, polish):
                result = fn(m)
                np.testing.assert_array_equal(predict(result, rows), reference)
                self.assertLessEqual(size(result), size(m))
                if strict:
                    self.assertLess(size(result), size(m))

    def test_repeated_signed_veto_all_assignments(self):
        a, b, c, d, e, f = [('pos', k) for k in 'abcdef']
        x = ('gt', a, ('or', b, c))
        y = ('gt', d, ('or', b, e))
        z = ('gt', f, ('or', b, ('neg', 'a')))
        rule = ('or', x, ('or', y, z))
        rows = np.asarray(list(itertools.product([-1., 0., 1.], repeat=6)))
        self.check(model(rule), rows)

    def test_dual_selector(self):
        a, b, c, d, e = [('neg', k) for k in 'abcde']
        rule = ('and', ('where', ('and', a, b), c, 1.),
                ('where', ('and', a, d), e, 1.))
        rows = np.asarray(list(itertools.product([-1., 1.], repeat=6)))
        self.check(model(rule), rows)

    def test_raw_idempotence_is_not_boolean_identity(self):
        # The repeated numeric input still needs its > 0.5 conversion.
        rows = [[v, -v, 0., 0., 0., 0.] for v in (-1., -0., 0., .25, .5, .75, 2.)]
        for op in ('and', 'or'):
            self.check(model((op, 'a', 'a'), (op, 'b', 'b')), rows, strict=False)

    def test_symmetric_bands_and_nonfinite_intermediates(self):
        tiny = np.nextafter(0., 1.)
        high = np.finfo(float).max
        v = [-high, -1., -tiny, -0., 0., tiny, 1., high]
        rows = np.asarray([[a, b, c, d, e, f] for a, b in itertools.product(v, v)
                           for c, d, e, f in [(0., 1., -0., 0.), (a, b, a, b)]])
        for u in ('a', ('mul', 'a', 2.), ('sub', ('mul', 'a', 2.), ('mul', 'c', 2.))):
            for x in ('b', ('mul', 'b', 2.), ('sub', ('mul', 'b', 2.), ('mul', 'd', 2.))):
                for minus in (('sub', 0., u), ('mul', -1., u), ('mul', u, -1.)):
                    low = ('gt', minus, x)
                    upper = ('gt', x, u)
                    inside = ('and', ('gt', u, x), ('gt', x, minus))
                    self.check(model(('or', upper, low), inside,
                                     ('where', low, 1., upper), ('signbit', minus)), rows)

    def test_numeric_gt_and_negative_zero(self):
        x, y = ('gt', 'a', 'b'), ('gt', 'a', 'c')
        w = ('where', x, -0., 1.)
        m = model(('or', x, y), ('signbit', w), ('signbit', ('sub', -0., w)),
                  ('or', ('gt', 'a', ('or', x, y)), ('gt', 'd', ('or', x, y))))
        rows = np.asarray(list(itertools.product([-2., -.0, .3, .9, 2.], repeat=4)))
        self.check(m, np.pad(rows, ((0, 0), (0, 2))), strict=False)

    def test_checked_inverse_and_budget(self):
        m = model(('pos', 'b'))
        m.update(format='portswitch-sr/2', bindings=[['guard', ('inv', 'a')]])
        self.assertIs(polish(m), m)
        self.assertIs(dual_factor(m, max_work=0), m)
        with self.assertRaises(ValueError):
            dual_factor(m, max_work=True)
        with self.assertRaises(ValueError):
            predict(dual_factor(m), [[0.]*6])

    def test_kernel_wrapper(self):
        m = model(('or', ('gt', ('sub', 0., 'a'), 'b'), ('gt', 'b', 'a')))
        graph, code, report = polished_kernel(simplify(m))
        rows = np.asarray(list(itertools.product([-1., 0., 1.], repeat=2)))
        data = np.pad(rows, ((0, 0), (0, 4)))
        np.testing.assert_array_equal(predict(graph, data), predict(m, data))
        self.assertIn('int step(', code)
        self.assertEqual(report['repeated_nodes'], 0)
