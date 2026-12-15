"""Unit tests for optional gate-conditioned continuous threshold refinement."""
import unittest
import numpy as np

from portswitch_sr.physics import evaluate, depth
from portswitch_sr.refine import _best_window, _predicate, refine_windows


class WindowTests(unittest.TestCase):
    def test_prefix_solution_matches_exhaustive_search(self):
        rng = np.random.default_rng(17)
        for n in range(1, 30):
            x = np.sort(rng.integers(-4, 5, size=n).astype(float))
            rewards = rng.choice([-1, 1], n)
            gain, lo, hi = _best_window(x, rewards)
            values = np.unique(x)
            expected = max(rewards[(x >= a) & (x <= b)].sum()
                           for a in values for b in values if b >= a)
            self.assertEqual(gain, expected)
            pred = evaluate(_predicate('x', lo, hi), {'x': x})
            self.assertEqual(gain, (rewards*pred).sum())

    def test_adjacent_float_threshold(self):
        x = np.array([1., np.nextafter(1., 2.), 2.])
        gain, lo, hi = _best_window(x, np.array([-1, 1, -1]))
        self.assertEqual(gain, 1)
        out = evaluate(_predicate('x', lo, hi), {'x': x})
        np.testing.assert_array_equal(out, [0, 1, 0])

    def test_edge_mask_addition_veto_and_fit_isolation(self):
        voltage = np.tile(np.repeat([-1., 0., 1.], 6), 3)
        gate = np.repeat([1., 1., 0.], 18)
        old_gate = np.repeat([0., 1., 0.], 18)
        env = {'vce1_prev':voltage, 'G1':gate, 'G1_prev':old_gate}
        true = (gate > old_gate) & (voltage == 0)
        rows = np.arange(36)
        for seed in (0, 1):
            labels = ~true if seed else true
            rule, = refine_windows(seed, env, rows, labels, 2, 16)
            self.assertLessEqual(depth(rule),16)
            np.testing.assert_array_equal(evaluate(rule, env), labels)
            perturbed = labels.copy()
            perturbed[36:] ^= True
            self.assertEqual(list(refine_windows(seed, env, rows, perturbed, 2, 16)), [rule])
            self.assertEqual(list(refine_windows(seed, env, rows, labels, 2, 2)), [])

    def test_tiny_gain_skipped(self):
        env = {'io_prev':np.arange(8.)}
        self.assertFalse(list(refine_windows(0,env,np.arange(8),np.arange(8)<3,1,20)))
