"""Verify compiled graphs on synthetic port networks and scalar exports."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from portswitch_sr import coupled
from portswitch_sr.export import _graph, export
from portswitch_sr.modal import _columns, _fit_ports, compile_trials, select_trials
from portswitch_sr.physics import Trace, model_cost, predict, recursive_predictions
from portswitch_sr.search import fit
from portswitch_sr.sweep import _subset, _validate_config
from test_coupled import synthetic


def sample(seed=19):
    params, history, previous, _ = synthetic(np.random.default_rng(seed), rows=41)
    n = previous.shape[1]
    arrays = dict(history, previous=previous)
    names = [key for _, keys in _columns(n) for key in keys]
    columns = [arrays[field] for field, _ in _columns(n)]
    model = coupled.compile_model(params)
    older = coupled.reconstruct_older(model, history)
    y = coupled.predict(model, history, previous, older)
    d = Trace(np.column_stack(columns), names, y, [f'S{k+1}' for k in range(n)],
              np.repeat([1, 2], [20, 21]), np.arange(len(y))*params['dt'])
    return model, d


class SharedGraph(unittest.TestCase):
    def test_graph_matches_numeric_operator_and_python_export(self):
        for seed in (9, 31, 154):
            source, d = sample(seed)
            graph = compile_trials(source, d.names, d.channels, 2)
            graph = json.loads(json.dumps(graph, allow_nan=False))
            self.assertEqual(model_cost(graph), len(_graph(graph)[0]))
            np.testing.assert_array_equal(predict(graph, d.X), d.y)
            with tempfile.TemporaryDirectory() as td:
                step = runpy.run_path(str(export(graph, Path(td)) / 'model.py'))['step']
                np.testing.assert_array_equal([step(x) for x in d.X], d.y)
                expected = []
                slots = [d.names.index('s'+str(j+1)+'_prev') for j in range(len(d.channels))]
                for j, row in enumerate(d.X):
                    x = row.copy()
                    if j and d.group[j] == d.group[j-1]:
                        x[slots] = expected[-1]
                    expected.append(step(x))
                np.testing.assert_array_equal(recursive_predictions(graph, d), expected)

    def test_names_and_validation(self):
        source, d = sample()
        with self.assertRaises(ValueError):
            compile_trials(source, d.names[1:], d.channels, 2)
        for stages in (0, 7, True, 1.5):
            with self.assertRaises(ValueError):
                compile_trials(source, d.names, d.channels, stages)
        for cfg in (dict(x_coupled='yes'), dict(x_series_trial=True), dict(x_reconstruct=1)):
            with self.assertRaises(ValueError):
                fit(None, **cfg)
            with self.assertRaises(ValueError):
                _validate_config(None, cfg)
        graph = compile_trials(source, d.names, d.channels, 1)
        for name in (d.names[0], 'unknown key', graph['bindings'][0][0]):
            with self.assertRaises(ValueError):
                _graph(dict(graph, bindings=graph['bindings']+[(name, 1)]))
        with self.assertRaises(ValueError):
            _graph(dict(graph, bindings=[('late', 'late')]))

    def test_denominator_errors_in_array_and_export(self):
        graph = dict(inputs=['v'], channels=['S1'], format='portswitch-sr/2',
                     bindings=[('r', ('inv', 'v'))], rules=[('pos', 'r')])
        with tempfile.TemporaryDirectory() as td:
            step = runpy.run_path(str(export(graph, Path(td)) / 'model.py'))['step']
            for value in (-1., 0.):
                with self.assertRaises(ValueError):
                    step([value])
                with self.assertRaises(ValueError):
                    predict(graph, [[value]])

    def test_time_follows_folds_and_missing_time_abstains(self):
        _, d = sample()
        subset = _subset(d, d.group == 2)
        np.testing.assert_array_equal(subset.time, d.time[20:])
        unknown = Trace(d.X, d.names, d.y, d.channels, d.group)
        with self.assertRaisesRegex(ValueError, 'time'):
            _fit_ports(unknown, .2, False)
        base = {}
        result, audit = select_trials(base, unknown, .2, 'search')
        self.assertIs(result, base)
        self.assertIn('abstained', audit)

    def test_timestamp_archive_rejects_objects_and_misalignment(self):
        _, d = sample()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace.npz"
            for timestamps in (None, d.time[:-1], d.time*np.nan, d.time):
                np.savez(path, X=d.X, names=d.names, channels=d.channels, group=d.group,
                         y=np.where(d.y == 2, 1, -d.y), time=timestamps)
                if timestamps is d.time:
                    np.testing.assert_array_equal(Trace.read(path).time, d.time)
                else:
                    with self.assertRaises(ValueError):
                        Trace.read(path)

    def test_no_stage_with_feedback_errors_can_win(self):
        source, d = sample()
        base = dict(search={}, rules=[0]*len(d.channels))
        bad = d.y.copy()
        bad[2, 0] = 0 if bad[2, 0] else 1
        with patch('portswitch_sr.modal._fit_ports', return_value=(source, {}, d.group == 1)), \
                patch('portswitch_sr.modal.predict', side_effect=[bad, bad, d.y, bad]), \
                patch('portswitch_sr.modal.recursive_predictions', return_value=bad):
            chosen, audit = select_trials(base, d, .2, 'search')
        self.assertIs(chosen, base)
        self.assertIsNone(audit['selected'])
        self.assertEqual(audit['trials'][2]['feedback']['fit_x'], 1)
