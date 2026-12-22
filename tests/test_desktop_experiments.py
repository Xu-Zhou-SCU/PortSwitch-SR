"""Check optional desktop models without importing empirical traces."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("tkinter"), "desktop requires Tkinter")
class DesktopExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from desktop import portswitch_desktop
        cls.app = portswitch_desktop

    def test_bundled_choices(self):
        app = self.app
        self.assertEqual({k for k in app.BUNDLES if k not in app.EXPERIMENTS},
                         {"TNPC", "NPC", "ANPC", "VSC"})
        for key in app.BUNDLES:
            if key not in app.EXPERIMENTS:
                self.assertEqual(app.experiment_note(key), "")
                continue
            parent = app.EXPERIMENTS[key]
            self.assertIn(parent, app.BUNDLES)
            self.assertEqual(app.BUNDLES[parent], app.BUNDLES[key])
            self.assertIn(f"{app.BUNDLES[key]} μs", app.experiment_note(key))
            model, original = app.bundled(key), app.bundled(parent)
            self.assertEqual(model["inputs"], original["inputs"])
            self.assertEqual(model["channels"], original["channels"])
            self.assertNotEqual(model["rules"], original["rules"])
        self.assertEqual(app.experiment_note(None), "")
        self.assertIn("闭锁", app.experiment_note("ANPC-26"))
        self.assertNotIn("X 等于本拍门极", app.experiment_note("NPC-890"))

    def test_npc_notice_and_export(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "rules"
            self.app.export_bundle("NPC-890", folder)
            model = json.loads((folder / "model.json").read_bytes())
            types = json.loads((folder / "operations.json").read_bytes())
            bundle = json.loads((folder / "bundle.json").read_bytes())
            self.assertEqual(model, self.app.bundled("NPC-890"))
            self.assertEqual(types["factored"], 890)
            self.assertFalse(bundle["formal_acceptance"])
            self.assertFalse(bundle["transfer_supported"])
            self.assertEqual(bundle["dt_us"], 10)
            for sub in ("", "export", "compact", "factored"):
                note = (folder / sub / "SCOPE.txt").read_text(encoding="utf8").strip()
                self.assertEqual(note, self.app.experiment_note("NPC-890"))
                self.assertIn("10 μs", note)
                self.assertIn("原精度", note)
            roles = json.loads((folder / "roles.json").read_bytes())
            self.assertEqual(roles["name"], "NPC-890")
            self.assertEqual(roles["strict"]["operators"], types["factored"])
            with self.assertRaises(FileExistsError):
                self.app.export_bundle("NPC-890", folder)

    def test_npc_scope_in_evaluation(self):
        model = self.app.bundled("NPC-890")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fields = dict(X=np.zeros((4, len(model["inputs"]))), names=model["inputs"],
                          y=np.zeros((4, len(model["channels"]))), channels=model["channels"],
                          group=[0, 0, 1, 1])
            trace = folder / "sample.npz"
            for name, times in (("timed", dict(time=[0, 1e-5, 0, 1e-5])), ("missing", {})):
                np.savez(trace, **fields, **times)
                out = folder / name
                self.app.evaluate_bundle("NPC-890", trace, out)
                report = json.loads((out / "evaluation.json").read_bytes())
                self.assertEqual(report["step_checked"], bool(times))
                self.assertFalse(report["formal_acceptance"])
                self.assertEqual(report["nominal_step_us"], 10)
                self.assertIn(self.app.experiment_note("NPC-890"), report["note"])
                self.assertIn(self.app.DISCLAIMER, report["note"])
            np.savez(trace, **fields, time=[0, 1e-5, 0, 5e-6])
            with self.assertRaises(ValueError):
                self.app.evaluate_bundle("NPC-890", trace, folder / "mixed")
            self.assertFalse((folder / "mixed").exists())

    def test_endpoint_refit_keeps_original_bundle_separate(self):
        app = self.app
        from examples.choose_shared import shared
        from portswitch_sr.export import _graph
        with TemporaryDirectory() as tmp:
            for name, before, after in [('NPC', 1062, 893), ('NPC-890', 890, 854)]:
                out = Path(tmp)/name
                out.mkdir()
                root = Path(app.__file__).resolve().parent
                source = app.bundled(name)
                changed = dict(source, rules=[0]*len(source['channels']))
                app.export_endpoints(root, changed, out, name, before)
                extra = out/'endpoints'
                self.assertFalse(extra.exists())
                app.export_endpoints(root, source, out, name, before)
                record = json.loads((extra/'complexity.json').read_bytes())
                graph = app.load_model(extra/'model.json')
                self.assertEqual(graph['search']['x_envelope'], 'extremes')
                self.assertEqual(source['search']['x_envelope'], 'both')
                self.assertEqual((record['before'], record['after']), (before, after))
                self.assertEqual(sum(n[0] not in ('input', 'literal') for n in _graph(graph)[0]), after)
                self.assertFalse(record['formal_acceptance'])
                self.assertFalse(record['transfer_supported'])
                self.assertEqual(record['inputs'], source['inputs'])
                self.assertEqual(record['channels'], source['channels'])
                self.assertIn('10 μs', (extra/'SCOPE.txt').read_text('utf8'))
                trial = app.load_model(root/'endpoints'/(name+'.json'))
                self.assertEqual((extra/'model.c').read_text('ascii'), shared(trial)[1])
