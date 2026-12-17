"""Data-free checks of the optional two-mode cycle resolver."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from portswitch_sr import coupled, cycles
from portswitch_sr.modal import _columns, compile_trials
from portswitch_sr.physics import Trace, predict


def sample(rows=61, seed=328):
    """A balanced three-branch network with scrambled signed line sensors."""
    rng = np.random.default_rng(seed)
    Q = np.array([[1., 1.], [-1., 1.], [0., -2.]])
    Q /= np.linalg.norm(Q, axis=0)
    raw = dict(N=np.eye(3), Q=Q, G=[.001, .2, .75], B=[0., .199, -.749],
               bias=[.5, .5, .5], dt=1e-4, frequency=50., h=.005, R=.02,
               plane=np.eye(2), J=[[0., -1.], [1., 0.]])
    archive = dict(coupled=dict(selected=4, persistence='half',
                                calibration=dict(calibrated_parameters=raw)))
    shape = (rows, 3)
    fields = {key: rng.normal(size=shape) for key in ('v', 'v2')}
    fields.update({key: rng.normal(size=(rows, 2)) @ Q.T for key in ('i', 'i2')})
    fields.update({key: rng.integers(2, size=shape) for key in ('g', 'gp')})
    fields.update(previous=rng.integers(3, size=shape))
    fields.update({key: rng.uniform(.1, .8, size=(rows, 1)) for key in ('dc', 'dc2', 'vf')})
    names = [name for _, keys in _columns(3) for name in keys]
    arrays = [fields[key] for key, _ in _columns(3)]
    for lag in ('', '2'):
        names.extend('io'+str(j)+'_prev'+lag for j in (7, 4, 8))
        arrays.append(fields['i'+lag][:, [1, 2, 0]]*[2., -4., .5])
    data = Trace(np.column_stack(arrays), names, None, ['S1', 'S2', 'S3'], np.arange(rows)//17)
    return archive, data


class CycleReplay(unittest.TestCase):
    def setUp(self):
        self.archive, self.data = sample()
        self.params = cycles.calibrate(self.archive, self.data)

    def test_training_correspondence_and_json_round_trip(self):
        params = json.loads(json.dumps(self.params, allow_nan=False))
        self.assertEqual([r['sensor'] for r in params['lines']],
                         ['io8_prev', 'io7_prev', 'io4_prev'])
        np.testing.assert_allclose([r['scale'] for r in params['lines']], [2., .5, -.25])
        self.assertTrue(all(r['second_lag_residual'] < 1e-9 for r in params['lines']))
        original = self.data.X.copy()
        y = cycles.predict(params, self.data)
        reverse = replace(self.data, names=self.data.names[::-1], X=self.data.X[:, ::-1],
                          y=np.full(y.shape, np.nan))
        np.testing.assert_array_equal(cycles.predict(params, reverse), y)
        np.testing.assert_array_equal(self.data.X, original)
        self.assertEqual(params, self.params)

    def test_reject_missing_or_ambiguous_sensors(self):
        column = self.data.names.index('io4_prev')
        with self.assertRaisesRegex(ValueError, 'line sensor'):
            cycles.calibrate(self.archive, replace(self.data,
                             names=self.data.names[:column]+self.data.names[column+1:],
                             X=np.delete(self.data.X, column, axis=1)))
        for replacement in (0., self.data.X[:, self.data.names.index('io7_prev')]):
            X = self.data.X.copy()
            X[:, column] = replacement
            with self.assertRaises(ValueError):
                cycles.calibrate(self.archive, replace(self.data, X=X))

    def test_second_lag_must_use_the_same_sensor_and_gain(self):
        for key in ('io8_prev2', 'ice2_prev2'):
            X = self.data.X.copy()
            X[-1, self.data.names.index(key)] += 1e-6
            with self.assertRaisesRegex(ValueError, 'second lag'):
                cycles.calibrate(self.archive, replace(self.data, X=X))

    def test_reject_wrong_trial_profile_or_channels(self):
        for alternate in (dict(selected=None), dict(selected=2), dict(persistence='off')):
            profile = dict(self.archive['coupled'], **alternate)
            with self.assertRaisesRegex(ValueError, 'four-trial'):
                cycles.calibrate(dict(coupled=profile), self.data)
        with self.assertRaisesRegex(ValueError, 'channels'):
            cycles.predict(self.params, replace(self.data, channels=self.data.channels[::-1]))
        with self.assertRaisesRegex(ValueError, 'feedback'):
            cycles.predict(self.params, self.data, feedback='yes')

    def test_series_modes_with_no_pairs_use_signed_affine_law(self):
        X = self.data.X.copy()
        X[:4, self.data.names.index('vfvd')] = [.1, 0., 0., .1]
        X[:4, self.data.names.index('ice1_prev')] = [0., -0., -0., 1e-12]
        X[:4, self.data.names.index('vce1_prev')] = [.5, -.1, .5, .5]
        query = replace(self.data, X=X)
        for mode in ('paired', 'series', 'series_wide', 'series_trend'):
            law = dict(mode=mode, slopes={'ice1_prev': 2.**-25}, shifts={'ice1_prev': 1},
                       signed=['ice1_prev'], series={})
            params = cycles.calibrate(dict(self.archive, underflow=law), self.data)
            _, a = cycles._prepare(params, query)
            np.testing.assert_array_equal(a['i'][:4, 0], [.6*2.**-25, -2.**-26, 0., 1e-12])
            self.assertTrue(np.signbit(a['i'][2, 0]))
        self.assertEqual(X[0, self.data.names.index('ice1_prev')], 0.)

    def test_nonempty_series_rejected_at_both_entry_points(self):
        law = dict(mode='series_trend', series={'ice1_prev': 'ice2_prev'})
        with self.assertRaisesRegex(ValueError, 'Series'):
            cycles.calibrate(dict(self.archive, underflow=law), self.data)
        with self.assertRaisesRegex(ValueError, 'Series'):
            cycles.predict(dict(self.params, underflow=law), self.data)

    def test_singular_current_fit_cannot_vote(self):
        model, a = cycles._prepare(self.params, self.data)
        for block in model['blocks']:
            block['w'] = [1., 0.]
        with self.assertRaisesRegex(ValueError, 'Singular'):
            cycles._project(model, a['v'], a['i'], a['dc'][:, 0], a['vf'],
                            a['previous'], a['line'], (3, 2, 0))

    def test_projection_matches_independent_weighted_least_squares(self):
        model, a = cycles._prepare(self.params, self.data)
        W = np.array([block['w'] for block in model['blocks']])
        line = a['line']*np.array([1.03, 1.01, .99])
        for power in (1, 2):
            x, y, _ = cycles._project(model, a['v'], a['i'], a['dc'][:, 0], a['vf'],
                                      a['previous'], line, (3, power, 0))
            expected = []
            for branch, measured in zip(a['i'], line):
                scale = abs(branch)**(-power/2)
                expected.append(np.linalg.lstsq(scale[:, None]*W, -scale*measured, rcond=None)[0])
            np.testing.assert_allclose(np.column_stack((x, y)), expected, rtol=1e-9, atol=1e-12)

    def test_period_uses_whole_strict_states_and_shortest_repeat(self):
        paths = np.array([[0, 1, 0, 1, 0], [1, 2, 0, 1, 2], [0, 1, 2, 2, 2],
                          [0, 1, 2, 1, 0], [0, 1, 1, 1, 2]])
        trace = [np.column_stack((row, np.ones(5))) for row in paths.T]
        np.testing.assert_array_equal(cycles._periods(trace), [2, 3, 1, 4, 0])
        trace[-1][0, 1] = 0
        self.assertEqual(cycles._periods(trace)[0], 0)

    def test_noncycles_match_the_scalar_graph_while_cycles_can_change(self):
        archive, data = sample(rows=4000)
        params = cycles.calibrate(archive, data)
        m, a = cycles._prepare(params, data)
        graph = compile_trials(m, data.names, data.channels, 4, persistence='half')
        initial, path, _ = cycles._run(m, a)
        np.testing.assert_array_equal(initial, predict(graph, data.X))
        period = cycles._periods(path)
        result = cycles.predict(params, data)
        np.testing.assert_array_equal(initial[period < 2], result[period < 2])
        self.assertTrue(np.any(initial != result))
        self.assertFalse(((result == 2) & (a['g'] == 0)).any())

    def test_first_self_consistent_root_is_gate_allowed(self):
        m, a = cycles._prepare(self.params, self.data)
        _, path, source = cycles._run(m, a)
        last = path[-1]
        found, winner = cycles._roots(m, a, source, last, np.ones_like(last, dtype=bool))
        self.assertTrue(found.any())
        volts = cycles._trial(m, coupled._prepare(m, a), source, winner)
        lo, hi = cycles._thresholds(m, a)[2:]
        expected = cycles._decide(volts, lo, hi, a['g'])
        np.testing.assert_array_equal(winner[found], expected[found])
        self.assertFalse(((winner == 2) & (a['g'] == 0) & found[:, None]).any())

    def test_enumeration_has_a_finite_per_row_cap(self):
        # Eight moving, gate-enabled ports already have 3**8 combinations.
        g = np.ones((1, 8), dtype=np.int8)
        with patch.object(cycles, '_trial', side_effect=AssertionError):
            found, _ = cycles._roots({}, {'g': g}, (), g, np.ones_like(g, bool))
        self.assertFalse(found.any())

    def test_history_or_unanimity_required_for_turn_on(self):
        # A two-cycle alternates OFF and controlled conduction. The first
        # port is historical, the second changes gate and needs all votes.
        a = dict(g=np.array([[1, 1, 1]]), gp=np.array([[1, 0, 0]]),
                 previous=np.array([[1, 0, 0]]), older=np.array([[1, 0, 0]]))
        off = np.zeros((1, 3), dtype=np.int8)
        on = np.array([[2, 2, 0]], dtype=np.int8)
        path = [off, on, off, on, off]
        for dissent in (True, False):
            votes = [(np.full_like(on, 2), None, None) for _ in range(12)]
            if dissent:
                votes[-1][0][0, 1] = 1
            with patch.object(cycles, '_roots', return_value=(np.array([False]), off)), \
                    patch.object(cycles, '_run', side_effect=votes) as mock:
                out = cycles._resolve({}, a, path, np.array([2]), (), off.copy())
            self.assertEqual(mock.call_count, 12)
            np.testing.assert_array_equal(out, [[2, 0 if dissent else 2, 0]])

    def test_feedback_matches_ordered_single_row_replay_and_resets(self):
        d = self.data
        original = d.X.copy()
        one, feedback = cycles.predict_pair(self.params, d)
        np.testing.assert_array_equal(one, cycles.predict(self.params, d))
        np.testing.assert_array_equal(feedback, cycles.predict(self.params, d, feedback=True))
        slots = [d.names.index(key) for key in dict(_columns(3))['previous']]
        ordered = []
        for i, row in enumerate(d.X):
            X = row[None, :].copy()
            if i and d.group[i] == d.group[i-1]:
                X[0, slots] = ordered[-1]
            ordered.append(cycles.predict(self.params, replace(d, X=X))[0])
        np.testing.assert_array_equal(ordered, feedback)
        np.testing.assert_array_equal(original, d.X)
        self.assertTrue((one != feedback).any())

    def test_feedback_rejects_missing_and_noncontiguous_groups(self):
        d = self.data
        for group in (None, d.group[:-1], np.full(len(d.X), np.nan), ['']*len(d.X),
                      ['a', 'b']+['a']*(len(d.X)-2)):
            with self.assertRaises(ValueError):
                cycles.predict_pair(self.params, replace(d, group=group))
