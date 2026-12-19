"""Exercise both desktop entry points without requiring an interactive display."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


class SymmetryStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import tkinter
        except ImportError:
            raise unittest.SkipTest('Tkinter unavailable')
        from desktop import portswitch_desktop
        cls.app = portswitch_desktop

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.app.bundled('TNPC')

    def trace(self, step):
        # Rank-one electrical histories exercise the real constraint and report paths.
        source = self.root/'input.npz'
        n = 24
        fields = dict(names=self.model['inputs'], channels=self.model['channels'],
                      X=np.ones((n, len(self.model['inputs']))), y=np.ones((n, 4)),
                      group=np.repeat([0, 1], n//2))
        if step is not None:
            fields['time'] = np.tile(np.arange(n//2), 2)*step*1e-6
        np.savez(source, **fields)
        return source

    def invoke(self, gui, source, bundle='TNPC'):
        if gui:
            result = []
            view = SimpleNamespace(model=self.model, train=[source], base=self.root, builtin=bundle,
                                   start=lambda label, work, done: done(work()),
                                   finish=lambda folder, note: result.append((folder, note)))
            self.app.Desktop.roles(view)
            return result[0]
        folder = self.root/'cli'
        with patch.object(sys, 'argv', ['desktop', '--symmetry-bundled', bundle, str(source), str(folder)]):
            self.app.main()
        return folder, ''

    def verify(self, gui, step):
        folder, status = self.invoke(gui, self.trace(step))
        report = json.loads((folder/'symmetry.json').read_bytes())
        self.assertIs(report['step_checked'], step is not None)
        self.assertEqual(report['nominal_step_us'], 5)
        message = '缺少时间戳，步长未核验' if step is None else '步长已核验 5 μs'
        page = (folder/'symmetry.html').read_text(encoding='utf8')
        self.assertIn(message, page)
        if gui:
            self.assertIn(message, status)
        self.assertTrue((folder/'symmetry_groups.csv').is_file())
        self.assertTrue((folder/'symmetry.csv').is_file())

    def test_cli_missing_time(self):
        self.verify(False, None)

    def test_cli_valid_time(self):
        self.verify(False, 5)

    def test_gui_missing_time(self):
        self.verify(True, None)

    def test_gui_valid_time(self):
        self.verify(True, 5)

    def test_wrong_time_rejected_before_writing(self):
        source = self.trace(10)
        for gui in (False, True):
            with self.assertRaises(ValueError):
                self.invoke(gui, source)
            self.assertEqual(list(self.root.iterdir()), [source])

    def test_custom_model_does_not_claim_validated_step(self):
        folder, status = self.invoke(True, self.trace(5), bundle=None)
        report = json.loads((folder/'symmetry.json').read_bytes())
        self.assertIs(report['step_checked'], False)
        self.assertIsNone(report['nominal_step_us'])
        self.assertIn('未指定标称步长', status)
        self.assertNotIn('缺少时间戳', status)
