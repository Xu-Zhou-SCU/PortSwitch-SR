"""Check local proposals and the final voltage trial against independent masks."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

from portswitch_sr import coupled
from portswitch_sr.export import export
from portswitch_sr.modal import _columns, compile_trials
from portswitch_sr.persistence import persist
from portswitch_sr.physics import evaluate, predict
from portswitch_sr.search import fit
from portswitch_sr.sweep import _validate_config
from test_coupled import synthetic


class PathPersistence(unittest.TestCase):
    def local(self, forward=False, gate=True, mode='half', wrong=False,
              remove=None, budget=30, support=2):
        gate_now = np.ones(9)
        sign = 1 if forward else -1
        env = {'vfvd': np.ones(9), 'vce1_prev': sign*2*gate_now,
               'vce1_prev2': sign*np.array([3.25, 3.5, 3.75, 3., 4., 3.25, 3.25, 3.25, 3.25]),
               'ice1_prev': sign*gate_now, 'ice1_prev2': sign*gate_now.copy()}
        env['ice1_prev2'][5] = 0.
        if gate:
            env['G1'] = gate_now
            env['G1_prev'] = gate_now.copy()
            env['G1_prev'][6] = 0.
        if remove:
            del env[remove]
        train = np.arange(9) < 7
        truth = np.ones((9, 1), bool)
        truth[-1, 0] = not wrong
        rules, logs = persist([0], env, truth, train, ~train, .1, support, budget, mode)
        return np.broadcast_to(evaluate(rules[0], env), (9,)), logs[0]

    def test_open_interval_and_gate_edges(self):
        for sign in (False, True):
            pred, log = self.local(forward=sign)
            np.testing.assert_array_equal(pred, [1, 0, 0, 0, 0, 0, 0, 1, 1])
            self.assertEqual(log[0]['fit_gain'], 1)
            self.assertEqual(log[0]['validation_gain'], 2)
            np.testing.assert_array_equal(self.local(forward=sign, mode='zero')[0],
                                          [1, 1, 1, 0, 0, 0, 0, 1, 1])

    def test_abstention(self):
        for options in (dict(wrong=True), dict(gate=False, forward=True),
                        dict(remove='G1_prev'), dict(remove='ice1_prev2'),
                        dict(support=10), dict(budget=2), dict(mode='off')):
            values, log = self.local(**options)
            self.assertEqual(log, [])
            self.assertFalse(values.any())
        self.assertEqual(self.local(gate=False)[0][6], 1)

    def test_invalid_settings(self):
        for mode in (False, None, .5, 'always'):
            with self.assertRaisesRegex(ValueError, 'x_persistence'):
                fit(None, x_persistence=mode)
            with self.assertRaisesRegex(ValueError, 'x_persistence'):
                _validate_config(None, {'x_persistence': mode})

    def test_only_final_trial_changes_with_same_path_and_gate(self):
        p, hist, prev, _ = synthetic(np.random.default_rng(107), 900)
        m = coupled.compile_model(p)
        old = coupled.reconstruct_older(m, hist)
        prev[::2] = old[::2]
        n = prev.shape[1]
        names = [k for _, cols in _columns(n) for k in cols]
        channels = [f'S{k+1}' for k in range(n)]
        X = np.column_stack([dict(hist, previous=prev)[k] for k, _ in _columns(n)])
        base, trials = coupled.predict(m, hist, prev, old, trace=True)
        stable = (prev == old) & (hist['g'] == hist['gp'])
        for mode, factor in [('off', 1.), ('half', .5), ('zero', 0.)]:
            low, high = m['bounds']
            lo = low*hist['vf']*np.where(stable & (prev == 1), factor, 1.)
            hi = high*hist['vf']*np.where(stable & (prev == 2), factor, 1.)
            oracle = np.where(trials[-1] < lo, 1, np.where(trials[-1] > hi, 2*hist['g'], 0))
            graph = compile_trials(m, names, channels, 2, persistence=mode)
            result = predict(json.loads(json.dumps(graph)), X)
            np.testing.assert_array_equal(result, oracle)
            if mode != 'off':
                self.assertTrue((base != result).any())
                self.assertFalse(((base != 0) & (result == 0)).any())
            with tempfile.TemporaryDirectory() as folder:
                step = runpy.run_path(str(export(graph, Path(folder)) / 'model.py'))['step']
                np.testing.assert_array_equal([step(x) for x in X[:40]], oracle[:40])
