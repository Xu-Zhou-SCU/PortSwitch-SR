"""Check the public snapshots without requiring access to study traces."""
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from portswitch_sr.export import export
from portswitch_sr.physics import predict


class SnapshotTests(unittest.TestCase):
    def test_regenerate(self):
        root = Path(__file__).resolve().parents[1] / 'models'
        for name in ('ANPC','NPC','TNPC','VSC','run05/NPC','run05/TNPC'):
            folder = root/name
            with self.subTest(name=name), TemporaryDirectory() as temp:
                blob = (folder/'model.json').read_bytes()
                model = json.loads(blob)
                ev = json.loads((folder/'evaluation.json').read_bytes())
                self.assertEqual(hashlib.sha256(blob).hexdigest(), ev['model_sha256'])
                self.assertEqual(model['search'], json.loads((folder/'config.json').read_bytes()))
                self.assertEqual(ev['one_step']['gate_violations'], 0)
                self.assertEqual(ev['state_feedback']['gate_violations'], 0)
                if 'baseline_sha256' in ev:
                    baseline = root/folder.name
                    previous = json.loads((baseline/'evaluation.json').read_bytes())
                    self.assertEqual(ev['baseline_sha256'],previous['model_sha256'])
                    for task, key in [('path_changes','s_errors'),('binary_changes','x_errors')]:
                        changes = ev[task]
                        self.assertEqual(changes['both_wrong'] + changes['fixed'],
                                         previous['one_step'][key])
                        self.assertEqual(changes['both_wrong'] + changes['regressed'],
                                         ev['one_step'][key])
                    self.assertEqual(sum(ev['path_changes']['per_channel_errors']),
                                     ev['one_step']['s_errors'])
                export(model,temp)
                for file in Path(temp).iterdir():
                    self.assertEqual(file.read_text(), (folder/file.name).read_text())
                spec = importlib.util.spec_from_file_location("kernel", Path(temp)/"model.py")
                gen = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(gen)
                rng = np.random.default_rng(2026)
                x = rng.normal(size=(200,len(model['inputs'])))
                for k, key in enumerate(model['inputs']):
                    if key.startswith('G'):
                        x[:,k] = rng.integers(2,size=len(x))
                    if key.startswith('s'):
                        x[:,k] = rng.integers(3,size=len(x))
                    if key == 'vfvd':
                        x[:,k] = 1e-5
                np.testing.assert_array_equal(predict(model,x), [gen.step(row) for row in x])
