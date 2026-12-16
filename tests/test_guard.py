import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from portswitch_sr.__main__ import main
from portswitch_sr.guard import guard_x
from portswitch_sr.physics import Trace, evaluate, recursive_predictions
from portswitch_sr.search import fit
from portswitch_sr.evolution import sample_rows


class TestGuard(unittest.TestCase):
    def test_parameter_preserved_at_zero_drop(self):
        env = dict(G1=np.zeros(6), vce1_prev=np.full(6, -.1), ice1_prev=np.full(6, -.2),
                   vce1_prev2=np.full(6, -.1), vfvd=np.zeros(6))
        valid = np.arange(6) >= 4
        args = dict(blocked=True, steps=0, support=2, max_depth=24, eps_u=0., limited=True)
        rule, edits = guard_x(1, 1, env, np.ones(6, bool), ~valid, valid, **args)
        self.assertEqual(len(edits), 1)
        # Static conduction, predicted crossing, jump, exact threshold, positive gate, ON.
        env.update(vfvd=np.array([.2,.05,.05,.1,.2,0.]),
                   vce1_prev2=np.array([-.1,-.16,-.4,-.1,-.1,-.1]),
                   G1=np.array([0,0,0,0,1,0]))
        np.testing.assert_array_equal(evaluate(rule, env), [0,0,1,0,1,1])

    def test_refuse_validation_damage_and_unsupported_tail(self):
        env = {'io_prev':np.arange(8.)}
        valid = np.arange(8) >= 6
        args = dict(blocked=False, steps=3, support=2, max_depth=20, eps_u=0.)
        y = np.arange(8) >= 4
        rule, edits = guard_x(0, 1, env, y, ~valid, valid, **args)
        np.testing.assert_array_equal(evaluate(rule, env), y)
        self.assertEqual(edits[0]['fit_gain'], 2)
        y[-1] = False
        self.assertEqual(guard_x(0, 1, env, y, ~valid, valid, **args), (0, []))
        y[4] = False
        self.assertEqual(guard_x(0, 1, env, y, ~valid, valid, **args), (0, []))

    def test_no_information_in_ties(self):
        train = np.arange(8) < 6
        rule, edits = guard_x(0, 1, {'io_prev':np.ones(8)}, np.arange(8)%2 == 0, train,
                              ~train, blocked=True, steps=1, support=2, max_depth=12, eps_u=0.)
        self.assertEqual((rule, edits), (0, []))
        for cfg in [dict(x_support=1), dict(x_limited=True), dict(x_tail_steps=-1),
                    dict(x_min_gain=0), dict(gap=-1), dict(regression_cost=0)]:
            with self.assertRaises(ValueError):
                fit(None, **cfg)

    def test_edge_sampling_uses_only_fit_rows(self):
        y = np.arange(200)%2 == 0
        env = {'G1':np.arange(200)%4 < 2, 'G1_prev':np.zeros(200)}
        fit_rows = np.arange(60,180)
        sample = sample_rows(env, y, fit_rows, 4, 40, True)
        self.assertTrue(set(sample) <= set(fit_rows))
        self.assertEqual(len(set(sample)), 40)
        self.assertEqual(y[sample].sum(), 20)
        self.assertGreaterEqual(env['G1'][sample].sum(), 20)

    def test_history_lags_and_audit_exit(self):
        d = Trace(np.array([1,0,0,0,0,1,0,0])[:,None], ['s1_prev2'],
                  np.zeros((8,1),dtype=int), ['S1'], np.repeat([0,1],4))
        model = dict(inputs=d.names, channels=d.channels, rules=['s1_prev2'])
        np.testing.assert_array_equal(recursive_predictions(model,d).ravel(), [1,0,1,0,0,1,0,1])
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(folder)
            # Omit absent optional metadata. None would create a pickled object array.
            np.savez(root/'d.npz', X=d.X, names=d.names, channels=d.channels,
                     group=d.group, y=d.y)
            self.assertIsNone(Trace.read(root/'d.npz').time)
            (root/'a.json').write_text(json.dumps(dict(model,rules=[0])))
            (root/'b.json').write_text(json.dumps(model))
            args = ['audit',str(root/'a.json'),str(root/'b.json'),str(root/'d.npz'),
                    '--out',str(root/'report.json'),'--require-zero-x']
            with self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 1)
            report = json.loads((root/'report.json').read_bytes())
            self.assertEqual(report['one_step']['regressed'], 2)
            self.assertEqual(report['feedback']['regressed'], 4)
            self.assertEqual(report['x_status'], 'nonzero')
            main(['audit',args[1],args[1],args[3],'--require-zero-x'])
