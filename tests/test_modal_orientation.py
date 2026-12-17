import json
import unittest

import numpy as np

from portswitch_sr import coupled, modal, underflow
from portswitch_sr.modal_orientation import reorient_modal
from portswitch_sr.physics import predict


def example():
    # Three voltage coordinates with a two-dimensional zero-sum current plane.
    basis = np.kron(np.eye(3), np.array([[1.], [-1.]]))/np.sqrt(2.)
    q = np.array([[1., 1.], [-1., 1.], [0., -2.]])/np.sqrt([2., 6.])
    params = dict(N=basis, Q=q, bias=np.full(6, .5), G=[.01, .3, .6],
                  B=[.001, .27, -.48], plane=np.eye(2), J=[[0., 1.], [-1., 0.]],
                  dt=.001, frequency=40., h=.012, R=.2)
    names = [key for _, keys in modal._columns(6) for key in keys]
    model = modal.compile_trials(coupled.compile_model(params), names,
                                 [f'S{i+1}' for i in range(6)], 2, 'half')
    model['search'] = dict(x_persistence='half')
    rng = np.random.default_rng(47)
    X = rng.normal(size=(256, len(names)))
    for j, key in enumerate(names):
        if key.startswith(('G', 's')):
            X[:, j] = rng.integers(3 if key.startswith('s') else 2, size=len(X))
        elif key.startswith(('udc', 'vfvd')):
            X[:, j] = np.abs(X[:, j])
    first = np.arange(len(X)) < len(X)//2
    model, _ = underflow.protect(model, dict(zip(names, X.T)), first, ~first,
                                 1e-6, 2, 'polarity')
    return json.loads(json.dumps(model, allow_nan=False)), params, X


class TestModalOrientation(unittest.TestCase):
    def test_reversal_and_recovery_guards(self):
        model, params, X = example()
        original = json.dumps(model)
        order = [3, 4, 1, 2, 5, 6]
        adjusted, meta = reorient_modal(model, params, order)
        self.assertEqual(meta['orientation'], -1)
        self.assertGreater(meta['changed_coefficients'], 0)
        self.assertEqual(json.dumps(model), original)
        guards = [pair for pair in model['bindings'] if pair[0].startswith('recovered_')]
        self.assertTrue(guards)
        self.assertEqual(guards, [p for p in adjusted['bindings'] if p[0].startswith('recovered_')])
        restored, _ = reorient_modal(adjusted, dict(params, J=meta['J']), order)
        self.assertEqual(restored, model)
        columns = []
        for _, names in modal._columns(len(order)):
            selected = [names[j-1] for j in order] if len(names) == len(order) else names
            columns.extend(model['inputs'].index(name) for name in selected)
        plain = predict(model, X[:, columns])[:, np.argsort(order)]
        base = predict(model, X)
        self.assertTrue(np.any(plain != base))
        np.testing.assert_array_equal(predict(adjusted, X[:, columns])[:, np.argsort(order)], base)

    def test_positive_orientation_and_rejections(self):
        model, params, _ = example()
        order = [3, 4, 5, 6, 1, 2]
        result, meta = reorient_modal(model, params, order)
        self.assertEqual((meta['orientation'], meta['changed_coefficients']), (1, 0))
        self.assertEqual(result, model)
        for invalid in ([1]*6, [1, 2], [2, 1, 3, 4, 5, 6], [True, 2, 3, 4, 5, 6]):
            with self.assertRaises(ValueError):
                reorient_modal(model, params, invalid)
        with self.assertRaises(ValueError):
            reorient_modal(model, dict(params, dt=.002), order)
        with self.assertRaises(ValueError):
            reorient_modal(model, {}, order)


if __name__ == '__main__':
    unittest.main()
