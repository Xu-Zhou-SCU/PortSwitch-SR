"""Exercise desktop reporting on signed-zero inputs without research data."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("tkinter"), "desktop requires Tkinter")
class DesktopZeroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from desktop import portswitch_desktop
        cls.app = portswitch_desktop

    def test_csv_signed_zeros_are_preserved_and_counted_per_history(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.csv"
            path.write_text("time,vfvd,G1,vce1,ice1,io14,S1\n"
                            "0,0,0,1,-0,1,0\n1,0,0,-0,+0,2,0\n"
                            "2,0,0,1,-0.0,3,0\n3,0,0,1,1,4,0\n", encoding="utf8")
            t = self.app.load_trace([path])
            bits = t.X.tobytes()
            m = dict(format="portswitch-sr/2", inputs=t.names, channels=t.channels,
                     bindings=[["direction", ["signbit", "ice1_prev"]]], rules=["direction"])
            r = self.app.evaluate(m, t, Path(tmp), same_source=True)
            self.assertEqual(t.X.tobytes(), bits)
            self.assertEqual(r, json.loads((Path(tmp) / "evaluation.json").read_bytes()))
            audit = r["signed_zeros"]
            self.assertTrue(audit["uses_signbit"] and audit["check_signs"])
            counts = audit["by_column"]
            self.assertEqual(set(counts), {p + lag for p in ("ice1", "vce1", "io14")
                                           for lag in ("_prev", "_prev2")})
            for k in ("ice1_prev", "ice1_prev2"):
                self.assertEqual(counts[k], {"positive_zero": 1, "negative_zero": 1})
            self.assertEqual(counts["vce1_prev"], {"positive_zero": 0, "negative_zero": 1})
            self.assertEqual(counts["io14_prev"], {"positive_zero": 0, "negative_zero": 0})
            self.assertFalse(r["formal_acceptance"])
            self.assertIn("无法判断", r["note"])
            with np.load(Path(tmp) / "predictions.npz", allow_pickle=False) as data:
                for mode in self.app.MODES:
                    np.testing.assert_array_equal(data[mode], [[0], [1]])
                    self.assertEqual(r[mode]["false_on"], 1)
                    self.assertEqual(r[mode]["false_off"], 0)
                    self.assertEqual(r[mode]["x_status"], "tolerance")

    def test_positive_zero_alone_is_worth_checking(self):
        names = ["io_prev3", "udc_prev", "Udcp1_prev2", "Udcn1_prev", "ice12_prev", "G1_prev"]
        t = self.app.Trace(np.ones((2, len(names))), names, np.zeros((2, 1)), ["S1"], np.zeros(2))
        model = dict(inputs=names, channels=t.channels, rules=[["signbit", "io_prev3"]])
        t.X[:, -1] = 0
        self.assertFalse(self.app.signed_zero_report(model, t)["check_signs"])
        t.X[0, 0] = 0
        audit = self.app.signed_zero_report(model, t)
        self.assertTrue(audit["check_signs"])
        self.assertEqual(set(audit["by_column"]), set(names[:-1]))
        self.assertEqual(audit["by_column"]["io_prev3"], {"positive_zero": 1, "negative_zero": 0})
        ordinary = self.app.signed_zero_report(dict(model, rules=[["pos", "io_prev3"]]), t)
        self.assertFalse(ordinary["uses_signbit"] or ordinary["check_signs"])
        self.assertEqual(ordinary["by_column"], audit["by_column"])

    def test_notices_keep_other_warnings(self):
        report = dict(same_source=True, bundled_model="model", step_checked=False,
                      gate_conflicts={"S1": 2}, signed_zeros={"check_signs": True})
        notice = self.app.evaluation_notice(report)
        for item in ("重叠", "步长未核", "门极", "正负零"):
            self.assertIn(item, notice)
        report.update(same_source=False, step_checked=True, gate_conflicts={},
                      signed_zeros={"check_signs": False})
        self.assertEqual(self.app.evaluation_notice(report), "双模式评估完成")
