"""Offline review tests need only the public calibration and synthetic data."""
import json
from pathlib import Path
import unittest

import numpy as np

from examples.phase_review import _check_step, _stages, bins, gate, mismatch, profile, review
from portswitch_sr.physics import predict


class PhaseReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / 'desktop'
        cls.model = json.loads((folder/'models17/VSC.json').read_bytes())
        cls.cal = json.loads((folder/'vsc_calibration.json').read_bytes())

    def test_alternation_is_only_a_trigger(self):
        states = np.array([[[2, 2, 1, 0], [0, 1, 0, 0], [2, 2, 0, 0], [0, 1, 0, 0]]])
        np.testing.assert_array_equal(gate(states), [[True, False, False, False]])
        self.assertFalse(gate(states[:, :3]).any())

    def test_intervals_preserve_zero_sign(self):
        low, high = bins(np.array([-0., 0.]))
        np.testing.assert_array_equal(low, [-2.**-25, 0.])
        np.testing.assert_array_equal(high, [-0., 2.**-25])
        self.assertTrue(np.signbit(high[0]))

    def test_graph_stage_order(self):
        m = self.model
        x = np.zeros((64, len(m['inputs'])))
        u = np.arange(64)
        for k in range(6):
            x[:, m['inputs'].index(f'G{k+1}')] = (u >> k) & 1
        stages = _stages(m)(x)
        np.testing.assert_array_equal(stages[:, -1], predict(m, x))
        with self.assertRaises(ValueError):
            _stages(dict(m, stages=3))

    def test_reject_incompatible_coordinates(self):
        m = self.model
        with self.assertRaises(ValueError):
            profile([], m['channels'], self.cal)
        x = np.zeros((2, len(m['inputs'])))
        x[:, m['inputs'].index('udc_prev')] = .1
        with self.assertRaises(ValueError):
            review(m, self.cal, x)
        x[:] = 0
        x[:, m['inputs'].index('G2')] = -.5
        with self.assertRaises(ValueError):
            review(m, self.cal, x)

    def test_ambiguous_zero_trace_does_not_force_conduction(self):
        m = self.model
        x = np.zeros((3, len(m['inputs'])))
        np.testing.assert_array_equal(review(m, self.cal, x), predict(m, x))

    def test_historical_gate_is_binary_in_both_modes(self):
        m = self.model
        for stage in (True, False):
            for name in ('G1_prev', 'G6_prev'):
                x = np.zeros((1, len(m['inputs'])))
                x[0, m['inputs'].index(name)] = .25
                with self.subTest(stage=stage, name=name), self.assertRaisesRegex(ValueError, 'gate'):
                    review(m, self.cal, x, project_first=stage)

    def test_step_is_checked_within_each_group(self):
        dt = self.cal['dt']
        groups = np.array([4, 4, 4, 7, 7])
        time = np.array([1., 1.+dt, 1.+2*dt, 0., dt*(1+1e-9)])
        _check_step(None, groups, dt)
        _check_step(time, groups, dt)
        for delta in (0., -dt, 2*dt, np.nan):
            time[-1] = delta
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, 'step'):
                _check_step(time, groups, dt)

    def test_calibration_matches_pair_geometry(self):
        names = self.model['inputs']
        channels = self.model['channels']
        for change in (dict(R=-1.), dict(dt=0.), dict(frequency=np.inf),
                       dict(frequency=1./self.cal['dt']), dict(h=[1.]),
                       dict(bias=np.zeros(6)), dict(G=[1., 1., 2.]),
                       dict(N=np.zeros((6, 3))), dict(Q=np.zeros((3, 2))),
                       dict(J=np.eye(2)), dict(plane=np.zeros((2, 2)))):
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                profile(names, channels, dict(self.cal, **change))
        with self.assertRaises(ValueError):
            profile([k.replace('io14_', 'io41_') for k in names], channels, self.cal)

    def test_signed_advance_only_reverses_the_inter_history_comparison(self):
        # With zero branch current and no switching, the projected voltage
        # is the source. Supply three samples of a rotating unit vector.
        T = np.asarray(self.cal['N']) @ np.asarray(self.cal['Q'])
        for sign in (-1, 1):
            cal = dict(self.cal, J=[[0, -sign], [sign, 0]])
            theta = sign * 2 * np.pi * cal['dt'] * cal['frequency']
            self.assertGreater(abs(np.sin(theta)), 1e-3)
            for names in (self.model['inputs'], self.model['inputs'][::-1]):
                d = profile(names, self.model['channels'], cal)
                x = np.zeros((1, len(names)))
                for lag, suffix in enumerate(('_prev', '_prev2', '_prev3')):
                    volts = T @ [np.cos(lag*theta), -np.sin(lag*theta)]
                    for j, voltage in enumerate(volts, 1):
                        x[0, names.index(f'vce{j}{suffix}')] = voltage
                forward, newest, w, v = mismatch(d, x)
                backward, same, wr, vr = mismatch(d, x, reverse=True)
                self.assertFalse((w | v | wr | vr).any())
                np.testing.assert_allclose(newest, [[1., 0.]], atol=1e-12)
                np.testing.assert_array_equal(newest, same)
                np.testing.assert_allclose(forward, 0., atol=1e-12)
                np.testing.assert_allclose(backward, 2*abs(np.sin(theta)), atol=1e-12)
