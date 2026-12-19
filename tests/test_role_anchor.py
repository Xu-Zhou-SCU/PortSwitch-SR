"""Independent on/off references for signed symmetry proposals."""
import unittest

import numpy as np

from portswitch_sr.physics import Trace, evaluate, predict
from portswitch_sr.role_pool import choose_anchored, independent_winners
from portswitch_sr.search import fit, pack, permute


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.env = {'G1': np.array([0., 0., 1., 1.]),
                    'G2': np.array([0., 1., 0., 0.]),
                    'io_prev': np.array([-0., 1., -1., 0.]),
                    'io_prev2': np.array([0., -0., -1., 1.])}
        self.spec = dict(channels=[2, 1], reverse=['io'])
        self.maps = [permute(list(self.env), self.spec, 2)]
        self.jobs = {(0, 'on'): (3, 12, 12, {('pos', 'G2'): 'boolean'}),
                     (1, 'on'): (3, 12, 0, {0: 'boolean'})}

    def bits(self, expr):
        return pack(np.broadcast_to(evaluate(expr, self.env), 4) > .5)

    def select(self, mode, candidates):
        anchors = independent_winners(self.jobs, self.bits)
        return choose_anchored(0, self.jobs, self.maps, self.bits, anchors, candidates, mode)

    def test_protect_recipient_even_if_source_becomes_perfect(self):
        proposed = [('pos', 'G1')]
        first, local = self.select('anchor', proposed)
        second, orbit = self.select('orbit_anchor', proposed)
        self.assertEqual(first['expr'], proposed[0])
        self.assertEqual(second['expr'], ('pos', 'G2'))
        self.assertEqual((local['veto'], orbit['mapped_veto']), (0, 1))

    def test_reject_moving_an_error_from_validation_to_training(self):
        self.jobs[0, 'on'] = (3, 12, 0, {('pos', 'G1'): 'boolean'})
        choice, note = self.select('anchor', ['G2'])
        self.assertEqual(note['veto'], 1)
        self.assertEqual(choice['validation_errors'], 2)

    def test_frozen_reference_survives_a_transfer(self):
        anchors = independent_winners(self.jobs, self.bits)
        self.jobs[0, 'on'][3]['G1'] = 'symmetry'
        choice, note = choose_anchored(0, self.jobs, self.maps, self.bits, anchors, [], 'orbit_anchor')
        self.assertFalse(note['replaced'])
        self.assertEqual(choice, anchors[0][0])

    def test_sign_bit_in_second_history_is_reversed(self):
        self.jobs[0, 'on'] = (3, 12, 6, {('pos', 'G1'): 'boolean'})
        self.jobs[1, 'on'] = (3, 12, 9, {('not', ('signbit', 'io_prev2')): 'boolean'})
        choice, note = self.select('orbit_anchor', [('signbit', 'io_prev2')])
        self.assertEqual(choice['validation_errors'] + choice['fit_errors'], 0)
        self.assertEqual(note['accepted'], 1)

    def test_no_transfer_of_carrier_or_use_of_gap_rows(self):
        self.jobs[0, 'on'] = (1, 12, 12, {('and', 'G1', 'G2'): 'boolean'})
        self.jobs[0, 'igbt'] = (1, 12, 3, {1: 'boolean'})
        self.assertEqual(set(independent_winners(self.jobs, self.bits)), {0, 1})
        self.env['G1'][1] = 1.
        choice, _ = self.select('anchor', ['G1'])
        self.assertEqual(choice['expr'], 'G1')

    def test_both_search_modes_with_native_carriers(self):
        names = ['G1', 'G2', 'ice1_prev', 'ice2_prev', 'vce1_prev', 'vce2_prev',
                 'ice1_prev2', 'ice2_prev2', 'vce1_prev2', 'vce2_prev2', 'io_prev', 'io_prev2']
        x = np.random.default_rng(28).normal(size=(96, len(names)))
        x[:, :2] = 1.
        y = 1 + (x[:, 2:4] > 0).astype(int)
        d = Trace(x, names, y, ['S1', 'S2'], np.repeat([0, 1], 48))
        for mode, roles in [('anchor', 1), ('orbit_anchor', 2)]:
            m, report = fit(d, iterations=0, role_pool=mode, symmetries=[self.spec])
            np.testing.assert_array_equal(predict(m, x) > 0, y > 0)
            for channel in d.channels:
                self.assertEqual(report[channel+'.igbt']['counts']['symmetry'], 0)
                self.assertEqual(report[channel+'.on']['role_pool']['roles'], roles)
