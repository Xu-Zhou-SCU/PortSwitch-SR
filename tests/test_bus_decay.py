import unittest

import numpy as np

from portswitch_sr.bus_decay import _adjacent, _estimate
from portswitch_sr.commutation import commutation_x
from portswitch_sr.physics import evaluate


class BusDecayTests(unittest.TestCase):
    def setUp(self):
        # Each synthetic trace has a recovery decision and a subsequent measurement.
        bus = np.array([2., 3., 2., 4., 3., 2., 3., 2., 4., 3.])
        drift = np.array([.1, .2, .3, .1, .2, .2, .1, .2, .1, .3])
        on = np.array([1, 1, 1, 1, 0, 0, 1, 0, 1, 0], bool)
        i = np.where(on, -.9, -.7)
        following = 1. - (.2 + .01*bus - .04*drift)
        stack = lambda a, b: np.column_stack((a, b)).ravel()
        x = stack(i, i+following)
        x2 = stack(i-1, i)
        u = stack(bus, bus)/2
        u2 = stack(bus-drift, bus)/2
        self.groups = np.repeat(np.arange(10), 2)
        self.time = np.tile([0., 1.], 10)
        self.train = self.groups < 6
        self.env = dict(G1=np.ones(20), G1_prev=np.ones(20), G2=self.time, G2_prev=np.zeros(20),
                        ice2_prev=x, ice2_prev2=x2, vce2_prev=x*2, vce2_prev2=x2*2,
                        a_prev=u, b_prev=u, a_prev2=u2, b_prev2=u2, vfvd=np.zeros(20))
        self.y = np.column_stack((np.ones(20), np.repeat(on, 2))).astype(bool)

    def propose(self, mode='bus_guard', rails=('a_prev', 'b_prev')):
        rules, logs = commutation_x([1, 0], self.env, self.y, self.train, ~self.train,
                                     band='off', decay=mode, boundary=False, rails=rails,
                                     groups=self.groups, time=self.time, support=2,
                                     eps_i=1e-6, max_depth=32)
        return rules[1], logs[1][0]

    def test_fit_and_rail_permutation(self):
        rule, log = self.propose()
        self.assertEqual(log['samples'], 4)
        np.testing.assert_allclose(log['weights'], [.2, .01, -.04])
        self.assertEqual((rule, log), self.propose(rails=('b_prev', 'a_prev')))
        np.testing.assert_array_equal(evaluate(rule, self.env)[::2], self.y[::2, 1])
        self.assertNotIn('inv', repr(rule))

    def test_quantized_bus_fallback(self):
        bounded, _ = self.propose()
        bare, _ = self.propose('bus')
        row = {k: v[0] for k, v in self.env.items()}
        row.update(a_prev2=row['a_prev'], b_prev2=row['b_prev'],
                   ice2_prev=-.81, ice2_prev2=-1.81)
        self.assertFalse(evaluate(bounded, row))
        self.assertTrue(evaluate(bare, row))

    def test_training_targets_exclude_validation_and_boundaries(self):
        solution = self.propose()
        self.env['ice2_prev'][13::2] = 1e5
        self.assertEqual(self.propose(), solution)
        train = np.ones(6, bool)
        mask = _adjacent(train, np.array([1, 1, 2, 2, 3, 3]), np.tile([0., 1.], 3))
        np.testing.assert_array_equal(mask, [1, 0, 1, 0, 1, 0])
        train[1] = False
        np.testing.assert_array_equal(_adjacent(train, np.zeros(6), np.arange(6)),
                                      [0, 0, 1, 1, 1, 0])

    def test_incomplete_evidence_keeps_previous_mode(self):
        original = self.propose('agreement')
        self.assertEqual(original, self.propose(rails=('a_prev', 'a_prev')))
        self.assertEqual(original, self.propose(rails=None))
        self.env['a_prev2'][1] += 1.
        self.assertEqual(original, self.propose())
        self.env['a_prev2'][1] -= 1.
        self.time[1] = 2.
        self.assertEqual(original, self.propose())
        self.time = None
        self.assertEqual(original, self.propose())

    def test_degenerate_design(self):
        self.assertIsNone(_estimate([], 2))
        self.assertIsNone(_estimate([np.ones((4, 10))], 2))
        self.assertIsNone(_estimate([np.zeros((4, 10))], 2))
        self.assertIsNone(_estimate([np.ones((4, 10))], 11))
        self.assertIsNone(_estimate([np.full((4, 10), np.nan)], 2))
