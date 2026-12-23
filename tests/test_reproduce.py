"""Regression tests for the separate, formula-free search entry point."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from desktop import reproduce as r


class SearchChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def sample(self, name='NPC', group=0, dt=10, file='train.npz'):
        inputs, outputs = r.layout(name)
        t = self.root/file
        np.savez(t, X=np.zeros((8, len(inputs))), names=inputs, channels=outputs,
                 y=np.zeros((8, len(outputs)), dtype='i1'), group=np.full(8, group),
                 time=np.arange(8)*dt*1e-6)
        return t

    def test_selection_precedes_search_and_sees_no_test(self):
        self.fit_fixture()

    def fit_fixture(self):
        train = self.sample()
        out = self.root/'fit'
        def fake(t, **opts):
            self.assertEqual(json.loads((out/'plan.json').read_bytes())['options'], opts)
            self.assertFalse((out/'model.json').exists())
            self.assertEqual(opts['iterations'], 0)
            return dict(inputs=t.names, channels=t.channels, rules=[0]*6), {}
        with patch.object(r, 'fit', side_effect=fake) as run:
            result = r.train(train, out)
            self.assertEqual(run.call_count, 1)
        self.assertFalse(result['formal_acceptance'])
        self.assertEqual(result['evaluation'], 'pending')
        self.assertTrue((out/'export/rules.csv').exists())
        with self.assertRaises(FileExistsError):
            r.train(train, out)
        return out

    def test_cross_requires_new_step_and_same_schema(self):
        f = self.fit_fixture()
        for name, dt, cross in [('NPC', 10, True), ('NPC', 5, False), ('TNPC', 5, True)]:
            with self.subTest(name=name, dt=dt, cross=cross), self.assertRaises(ValueError):
                r.evaluate(f, [self.sample(name, 1, dt, 'test.npz')], self.root/'eval', cross)
        with self.assertRaises(ValueError):
            r.evaluate(f, [self.root/'train.npz'], self.root/'eval', False)
        self.assertFalse((self.root/'eval').exists())

    def test_frozen_eval_and_mixed_inputs(self):
        f = self.fit_fixture()
        a = self.sample('NPC', 1, 5, 'a.npz')
        b = self.sample('NPC', 2, 5, 'b.npz')
        with patch.object(r, 'fit', side_effect=AssertionError):
            report = r.evaluate(f, [a, b], self.root/'eval', True)
        for mode in ('one_step', 'feedback'):
            self.assertEqual(report[mode]['decisions'], 96)
        self.assertTrue(report['cross_step'])
        self.assertFalse(report['formal_acceptance'])
        with self.assertRaises(ValueError):
            r.traces([a, a])
        with self.assertRaises(ValueError):
            r.traces([a, self.sample('NPC', 2, 8, 'c.npz')])
        (f/'model.json').write_text('{}')
        with self.assertRaises(ValueError):
            r.frozen(f)

    def test_four_layouts_from_columns(self):
        for name in r.LAYOUTS:
            t = r.Trace.read(self.sample(name))
            self.assertEqual(r.identify(t), name)
            self.assertEqual(r.step_us(t), 10)
            opts, _ = r.settings(name, 97)
            self.assertEqual(opts['iterations'], 0)
            self.assertFalse({'rules', 'bindings', 'model'} & set(opts))
            self.assertEqual(opts.get('path_pairs'), None if name == 'VSC' else 'held_port')

    def test_invalid_history_time_and_gate(self):
        t = r.Trace.read(self.sample())
        t.time[3] = t.time[2]
        with self.assertRaises(ValueError):
            r.step_us(t)
        t.X[0, 0] = 2
        with self.assertRaises(ValueError):
            r.identify(t)
        t.names[0] = 'truth'
        with self.assertRaises(ValueError):
            r.identify(t)

    def test_feedback_works_without_temporary_storage(self):
        t = r.Trace.read(self.sample('TNPC'))
        m = dict(inputs=t.names, channels=t.channels, rules=['s1_prev', 0, 0, 0])
        t.X[0, t.names.index('s1_prev')] = 2
        with patch('tempfile.TemporaryDirectory', side_effect=PermissionError):
            y = r.recursive_predictions(m, t)
        self.assertTrue((y[:, 0] == 2).all())
        m['rules'][0] = 'unknown_variable'
        with self.assertRaises(ValueError):
            r.recursive_predictions(m, t)

    def test_block_external_calls(self):
        for event in ('socket.connect', 'subprocess.Popen', 'socket.getaddrinfo', 'os.system'):
            with self.assertRaises(PermissionError):
                r.guard(event, ())
