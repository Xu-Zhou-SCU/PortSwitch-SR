import unittest

import numpy as np

from examples.reduction_audit import _qr, _sum, audit


class TestReductionAudit(unittest.TestCase):
    def test_odd_tree_and_layout(self):
        data = np.arange(39., dtype=float)
        self.assertEqual(_sum(data[::2]), sum(data[::2]))
        self.assertEqual(_sum(data), sum(data))
        self.assertEqual(_sum(data[:1]), 0.)
        x = np.random.default_rng(997).normal(size=(129, 6))
        copy = x.copy()
        a = audit(x, 2)
        b = audit(np.asfortranarray(x), 2)
        self.assertEqual(a['ordered_qr'], b['ordered_qr'])
        np.testing.assert_array_equal(copy, x)
        self.assertEqual(a['original'][0]['coefficients'],
                         a['ordered_residual'][0]['coefficients'])

    def test_known_fit_and_dependent_columns(self):
        x = np.random.default_rng(521).normal(size=(241, 5))
        coef = np.array([.12, 1.7, -.2, -.81, 0.])
        y = x@coef
        np.testing.assert_allclose(_qr(x, y), coef, rtol=1e-12, atol=1e-14)
        x[:, 1] = x[:, 0]
        with self.assertRaises(ValueError):
            _qr(x, y)

    def test_shape_and_edge_cases(self):
        for x, order in ((np.ones((9, 6)), 2), (np.ones(3), 1),
                         (np.zeros((8, 5)), 2), (np.full((7, 6), np.nan), 1),
                         (np.zeros((8, 6)), 3)):
            with self.assertRaises(ValueError):
                audit(x, order)
