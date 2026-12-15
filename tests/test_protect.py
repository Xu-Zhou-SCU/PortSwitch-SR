import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from portswitch_sr.physics import Trace
from portswitch_sr.protect import main, protect


class ProtectionTests(unittest.TestCase):
    def setUp(self):
        self.data = Trace(np.array([[0., 0.], [1., 1.]]), ['s1_prev', 's2_prev'],
                          np.array([[1, 1, 0], [1, 0, 0]], dtype=np.int8),
                          ['S1', 'S2', 'S3'], np.zeros(2, dtype=int))

    def model(self, *rules):
        return dict(format='portswitch-sr/1', inputs=self.data.names, channels=self.data.channels,
                    state_codes={'off': 0, 'diode': 1, 'igbt': 2}, rules=list(rules))

    def test_partial_improvement_with_no_regression(self):
        old = self.model(0, 0, 0)
        new = self.model(1, 1, 1)
        chosen, report = protect(old, new, self.data)
        self.assertEqual(chosen['rules'], [1, 0, 0])
        self.assertEqual(old['rules'], [0, 0, 0])
        self.assertEqual(report['attempted_channels'], ['S1'])
        self.assertTrue(report['accepted'])
        self.assertEqual(report['x_status'], 'nonzero')
        for stats in report['final'].values():
            self.assertEqual((stats['fixed'], stats['regressed'], stats['x_errors']), (2, 0, 1))

    def test_mixed_feedback_causes_rollback(self):
        old = self.model(0, 0, ['and', 's1_prev', ['not', 's2_prev']])
        chosen, report = protect(old, self.model(1, 1, 0), self.data)
        self.assertEqual(report['attempted_channels'], ['S1'])
        self.assertEqual(report['assembly']['one_step']['regressed'], 0)
        self.assertEqual(report['assembly']['feedback']['regressed'], 1)
        self.assertFalse(report['accepted'])
        self.assertEqual(chosen['rules'], old['rules'])
        self.assertEqual(chosen['selection']['candidate_channels'], [])

    def test_reject_invalid_gate_and_codes(self):
        old = self.model(0, 0, 0)
        with self.assertRaises(ValueError):
            protect(old, self.model(2, 1, 0), self.data)
        with self.assertRaises(ValueError):
            protect(old, dict(old, state_codes={}), self.data)

    def test_strict_cli_persists_counts_and_digests_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            src, dest = p / 'dev.npz', p / 'out'
            d = self.data
            np.savez(src, X=d.X, names=d.names, y=-d.y, channels=d.channels, group=d.group)
            files = [p / 'baseline.json', p / 'candidate.json']
            for file, model in zip(files, [self.model(0, 0, 0), self.model(1, 1, 0)]):
                file.write_text(json.dumps(model), encoding='utf8')
            args = [*map(str, files), str(src), '--out', str(dest), '--require-zero-x']
            with self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 1)
            report = json.loads((dest / 'selection.json').read_bytes())
            self.assertEqual(report['sha256']['development'], hashlib.sha256(src.read_bytes()).hexdigest())
            self.assertEqual(report['final']['feedback']['x_errors'], 1)
            with self.assertRaises(FileExistsError):
                main(args)
