import unittest

import numpy as np

from examples.audit_admittance import scan


def trace(seed, shift, change=2., length=200):
    v = np.random.default_rng(seed).normal(size=length)
    current = np.zeros_like(v)
    for k in range(1, length):
        current[k] = .7*current[k-1] + .1*v[k] + .2*v[k-1]
    current[shift:] += change*v[shift:]
    return v, current


class PortScan(unittest.TestCase):
    def test_find_mixed_memory_sample(self):
        for shift in (53, 114, 146):
            out = scan(*trace(13, shift))
            self.assertEqual(out['omitted_index'], shift)
            for key in ('delta_direct', 'delta_delayed'):
                self.assertAlmostEqual(out[key], 2.)
            self.assertLess(out['residual_sum_squares'], 1e-22)

    def test_reference_uses_its_own_anchors(self):
        result = scan(*trace(25, 90, -.4), reference=trace(29, 121, -.4, 231))
        self.assertEqual(result['omitted_index'], 90)
        self.assertAlmostEqual(result['delta_delayed'], -.4)

    def test_no_excitation_or_change(self):
        for pair in [(np.ones(90), np.ones(90)), trace(19, 40, 0)]:
            with self.assertRaises(ValueError):
                scan(*pair)

    def test_bad_observations(self):
        u, i = trace(23, 75)
        for pair in [(u[:, None], i), (u, i[:-1]), (u * np.nan, i), (u[:10], i[:10])]:
            with self.assertRaises(ValueError):
                scan(*pair)
        for f in (-1, 0, .5, np.nan):
            with self.assertRaises(ValueError):
                scan(u, i, fraction=f)
