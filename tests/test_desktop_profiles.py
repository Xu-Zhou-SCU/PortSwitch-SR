"""Profile selection, signed training data and exact rates without private data."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np


@unittest.skipUnless(importlib.util.find_spec("tkinter"), "desktop requires Tkinter")
class DesktopProfiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from desktop import portswitch_desktop as app
        cls.app = app

    def trace(self, name="ANPC"):
        model = self.app.bundled(name)
        return self.app.Trace(np.zeros((80, len(model["inputs"]))), model["inputs"],
                              np.zeros((80, len(model["channels"])), dtype=np.int8),
                              model["channels"], np.zeros(80, dtype=int),
                              np.arange(80) * self.app.BUNDLES[name] * 1e-6)

    def test_settings_only(self):
        for name in ("TNPC", "NPC", "ANPC", "VSC"):
            portable = self.app.fit_options(name, "ports")
            research = self.app.fit_options(name, "research")
            if len(portable.get("x_rails") or []) == 2:
                self.assertEqual(self.app.fit_options(name, "bus"), dict(portable, x_decay="bus_guard"))
                self.assertEqual(self.app.fit_options(name, "series"),
                                 dict(portable, x_decay="bus_guard", path_pairs="series_rails"))
                self.assertEqual(self.app.fit_options(name, "slew"),
                                 dict(portable, x_decay="bus_guard", path_pairs="series_port"))
                self.assertEqual(self.app.fit_options(name, "complement"),
                                 dict(portable, x_decay="bus_guard", path_pairs="held_port"))
            else:
                with self.assertRaises(ValueError):
                    self.app.fit_options(name, "complement")
                with self.assertRaises(ValueError):
                    self.app.fit_options(name, "bus")
                with self.assertRaises(ValueError):
                    self.app.fit_options(name, "series")
                with self.assertRaises(ValueError):
                    self.app.fit_options(name, "slew")
            self.assertEqual(portable["iterations"], 0)
            self.assertEqual(portable["x_envelope"], "extremes")
            self.assertEqual(portable["role_pool"], "compact")
            self.assertEqual(research["seed"], 97)
            self.assertNotIn("rules", portable)
            self.assertNotIn("rules", research)
            self.assertTrue(portable["symmetries"])
            for key, value in research.items():
                self.assertEqual(self.app.bundled(name)["search"][key], value)
        for args in [("NPC-890", "ports"), ("TNPC", "madeup"), ("../NPC", "research")]:
            with self.assertRaises(ValueError):
                self.app.fit_options(*args)

    def test_training_identity(self):
        t = self.trace()
        old = self.app.trace_digest(t)
        t.X[1, 0] = -0.
        self.assertNotEqual(old, self.app.trace_digest(t))
        t.X[1, 0] = 0.
        self.assertEqual(old, self.app.trace_digest(t))
        t.y[1, 0] = 1
        self.assertNotEqual(old, self.app.trace_digest(t))

    def test_bad_step_gate_schema_and_missing_runtime(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            t = self.trace("NPC")
            with self.assertRaises(ValueError):
                self.app.fit_profile(t, p, "NPC", "research")
            with self.assertRaises(ValueError):
                self.app.fit_profile(t, p, "TNPC", "ports")
            t.X[2, t.names.index("G1")] = 3
            with self.assertRaises(ValueError):
                self.app.fit_profile(t, p, "NPC", "ports")
            t.X[:] = 0
            t.time[:] *= 2
            with self.assertRaises(ValueError):
                self.app.fit_profile(t, p, "NPC", "ports")
            missing = self.app.Trace(t.X, t.names, t.y, t.channels, t.group)
            with self.assertRaises(ValueError):
                self.app.fit_profile(missing, p, "NPC", "ports")
            self.assertEqual(list(p.iterdir()), [])

    def test_profile_refit_replay_and_reimport(self):
        app = self.app
        t = self.trace()
        with TemporaryDirectory() as tmp, patch.object(app, "fit_external") as external:
            p = Path(tmp)
            app.fit_profile(t, p, "ANPC", "ports")
            external.assert_not_called()
            model = app.load_model(p/"model.json")
            self.assertEqual(model["fit_profile"]["name"], "ANPC")
            self.assertEqual(json.loads((p/"training.json").read_bytes())["rows"], len(t.X))
            self.assertNotEqual(model["rules"], app.bundled("ANPC")["rules"])
            report = app.evaluate(model, t, p)
            self.assertTrue(report["same_source"] and report["step_checked"])
            self.assertIsNone(report["bundled_model"])
            self.assertEqual(len((p/"accuracy.csv").read_text(encoding="utf-8-sig").splitlines()), 3)
            t.time[:] *= 2
            with self.assertRaises(ValueError):
                app.evaluate(model, t, p)

    def test_display_counts_distinguish_pending_zero_and_path_errors(self):
        counts = self.app.error_counts
        self.assertEqual(counts(None), ('X  —', 'S  —', '判断数  —'))
        self.assertEqual(counts(dict(labels=24000, x_errors=0, s_errors=9)),
                         ('X  0 次', 'S  9 次', '共 24,000 次判断'))
        self.assertEqual(counts(dict(labels=10**10, x_errors=1, s_errors=1001)),
                         ('X  1 次', 'S  1,001 次', '共 10,000,000,000 次判断'))
        with self.assertRaises(ValueError):
            counts(dict(labels=10, x_errors=2, s_errors=1))

    def test_rates_keep_x_separate(self):
        self.assertEqual(self.app.rates(dict(labels=10, x_errors=1, s_errors=2)),
                         {"x": .9, "s": .8})
        self.assertEqual(self.app.percent(1.), "100.000000%")
        self.assertEqual(self.app.percent(1 - 1e-10), "<100%")
        for n, x, s in [(0, 0, 0), (4, 1, 0), (4, 0, 5)]:
            with self.assertRaises(ValueError):
                self.app.rates(dict(labels=n, x_errors=x, s_errors=s))
