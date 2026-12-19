"""Development-only fit comparison, with synthetic traces and pure counter tests."""
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from examples.compare_fits import compare, quant, run, variants
from examples.late_guard import select
from portswitch_sr.physics import Trace


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = {
            key: dict(labels=20, baseline_x_errors=3, x_errors=2, false_on=2,
                      false_off=0, fixed=1, regressed=0, s_prior=5, s_errors=4)
            for key in product(("nominal", "fp16", "fp32", "sig4", "current32", "voltage32"),
                               ("one_step", "feedback"))
        }

    def test_missing_or_extra_case(self):
        self.assertTrue(select(self.rows, 7, 7)["use_trial"])
        removed = self.rows.pop(("sig4", "feedback"))
        with self.assertRaises(ValueError):
            select(self.rows, 7, 7)
        self.rows["other", "feedback"] = removed
        with self.assertRaises(ValueError):
            select(self.rows, 7, 7)

    def test_conflicting_counts(self):
        for flags in (dict(labels=19), dict(x_errors=3), dict(s_errors=1),
                      dict(fixed=4), dict(fixed=True), dict(false_off=-1)):
            rows = self.rows.copy()
            rows["nominal", "one_step"] = dict(rows["nominal", "one_step"], **flags)
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                select(rows, 1, 0)
        for cost in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                select(self.rows, cost, 0)

    def test_stressed_regression_vetoes_nominal_gain(self):
        self.rows["fp16", "feedback"].update(fixed=2, regressed=1)
        self.assertEqual(select(self.rows, 7, 6), dict(use_trial=False, reasons=["new_x"]))
        self.rows["nominal", "one_step"]["s_errors"] = 6
        self.assertEqual(select(self.rows, 7, 8)["reasons"], ["complexity", "more_s", "new_x"])

    def test_complexity_and_nominal_limit(self):
        for r in self.rows.values():
            r.update(fixed=0, x_errors=3, false_off=1, s_errors=5)
        self.assertEqual(select(self.rows, 7, 7)["reasons"], ["no_gain"])
        self.assertTrue(select(self.rows, 7, 6)["use_trial"])
        self.rows["nominal", "feedback"].update(baseline_x_errors=10, x_errors=10,
                                                 false_on=9, s_prior=10, s_errors=10)
        self.assertEqual(select(self.rows, 7, 6)["reasons"], ["over_limit"])


class FitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.prior = self.folder / "prior.json"
        self.trial = self.folder / "trial.json"
        self.trace = self.folder / "development.npz"
        self.output = self.folder / "chosen"
        self.names = ["G1", "G1_prev", "s1_prev", "ice1_prev", "vce1_prev", "vfvd"]
        self.model = dict(inputs=self.names, channels=["S1"], rules=[0])
        self.prior.write_text(json.dumps(self.model), encoding="utf8")
        self.trial.write_text(json.dumps(dict(self.model, rules=["G1"])), encoding="utf8")
        self.x = np.zeros((6, 6))
        self.x[:, 0] = [1, 0, 0, 0, 1, 1]
        self.x[:, 1:3] = np.array([1, 1, 0, 0, 0, 1])[:, None]
        self.x[:, 3:] = [.123456789, -.987654321, .000123456]
        self.arrays = dict(X=self.x, names=self.names, channels=["S1"],
                           y=-self.x[:, :1].astype(np.int8), group=[0, 0, 0, 1, 1, 1],
                           time=[0., 1., 2., 0., 1., 2.])
        np.savez(self.trace, **self.arrays)

    def test_cli_selects_and_preserves_a_fit(self):
        cmd = [sys.executable, "-B", "-m", "examples.compare_fits", str(self.prior),
               str(self.trial), str(self.trace), str(self.output)]
        subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True)
        report = json.loads((self.output / "report.json").read_bytes())
        self.assertEqual(report["selected"], "trial")
        self.assertEqual(len(report["records"]), 12)
        self.assertEqual((self.output / "model.json").read_bytes(), self.trial.read_bytes())
        for r in report["records"].values():
            self.assertEqual((r["fixed"], r["regressed"], r["s_errors"]), (3, 0, 0))
            self.assertEqual(r["by_group"]["1"]["by_channel"]["S1"]["s_fixed"], 2)
        with self.assertRaises(FileExistsError):
            run(self.trial, self.prior, self.trace, self.output)

    def test_independent_feedback_resets_per_group(self):
        trial = dict(self.model, rules=["s1_prev"])
        report = compare(self.model, trial, Trace.read(self.trace))
        self.assertEqual(report["selected"], "prior")
        a, b = (report["records"]["nominal_" + m] for m in ("one_step", "feedback"))
        self.assertEqual((a["x_errors"], b["x_errors"]), (2, 4))
        self.assertEqual(b["by_group"]["0"]["false_on"], 2)
        self.assertEqual(b["by_group"]["1"]["false_off"], 2)
        self.assertEqual(b["s_prior"], 3)

    def test_feedback_lag_and_cross_channel_accounting(self):
        names = ["s1_prev2", "s2_prev", "io_prev"]
        channels = ["S1", "S2"]
        x = np.array([[1, 0, .5], [0, 0, .5], [0, 0, .5], [0, 0, .5],
                      [0, 1, .5], [1, 0, .5], [0, 0, .5], [0, 0, .5]])
        truth = np.zeros((8, 2), dtype=np.int8)
        data = Trace(x, names, truth, channels, np.repeat([1, 2], 4))
        a = dict(inputs=names, channels=channels, rules=["s1_prev2", "s2_prev"])
        b = dict(a, rules=[0, 0])
        records = compare(a, b, data)["records"]
        for key, item in records.items():
            expected = 8 if key.endswith("feedback") else 3
            self.assertEqual(item["s_fixed"], expected)
            self.assertEqual(item["fixed"], expected)
            self.assertEqual(sum(block["s_fixed"] for g in item["by_group"].values()
                                 for block in g["by_channel"].values()), expected)
        self.assertEqual(records["fp32_feedback"]["by_group"]["2"]["by_channel"]["S2"]["fixed"], 4)

    def test_declines_incompatible_model_or_states(self):
        for change in (dict(channels=["S2"]), dict(rules=[3]),
                       dict(state_codes=dict(off=0, diode=2, igbt=1)),
                       dict(inputs=self.names[::-1]), dict(rules=["unknown"])):
            self.trial.write_text(json.dumps(dict(self.model, **change)), encoding="utf8")
            with self.subTest(change=change), self.assertRaises(ValueError):
                run(self.prior, self.trial, self.trace, self.output)
            self.assertFalse(self.output.exists())

    def test_declines_invalid_traces_without_writing(self):
        bad = self.x.copy()
        bad[1, 1] = .5
        overflow = self.x.copy()
        overflow[2, 3] = 1.e8
        bad_state = self.x.copy()
        bad_state[-1, 2] = -1
        for change in (dict(group=[0, 1, 0, 1, 1, 1]), dict(time=[0, 2, 1, 0, 1, 2]),
                       dict(time=[0, 0, 1, 0, 1, 2]), dict(names=self.names[::-1]),
                       dict(X=bad), dict(X=bad_state), dict(X=overflow),
                       dict(y=np.full((6, 1), 2)), dict(X=self.x * np.nan)):
            np.savez(self.trace, **dict(self.arrays, **change))
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                run(self.prior, self.trial, self.trace, self.output)
            self.assertFalse(self.output.exists())

    def test_precision_scopes_and_decimal_ties(self):
        data = dict(variants(self.x, self.names))
        self.assertEqual(len(data), 6)
        for x in data.values():
            np.testing.assert_array_equal(x[:, [0, 1, 2, 5]], self.x[:, [0, 1, 2, 5]])
        np.testing.assert_array_equal(data["current32"][:, 3], self.x[:, 3].astype(np.float32))
        np.testing.assert_array_equal(data["current32"][:, 4], self.x[:, 4])
        np.testing.assert_array_equal(data["voltage32"][:, 3], self.x[:, 3])
        np.testing.assert_array_equal(data["voltage32"][:, 4], self.x[:, 4].astype(np.float32))
        np.testing.assert_array_equal(data["fp16"][:, 3:5], self.x[:, 3:5].astype(np.float16))
        points = np.array([-0., 1.2345, 2.3455, -9.8765, 1.234567e-310, 3.14159e22])
        expected = np.array([float(format(x, ".4g")) for x in points])
        np.testing.assert_array_equal(quant(points, "sig4").view("u8"), expected.view("u8"))
        with self.assertRaises(ValueError):
            list(variants(self.x, [*self.names[:-1], "other_prev"]))

    def test_operator_count_and_s_only_change(self):
        p = dict(self.model, rules=[["mul", 2., "G1"]])
        q = dict(self.model, rules=["G1"])
        report = compare(p, q, Trace.read(self.trace))
        self.assertEqual((report["prior_ops"], report["trial_ops"]), (1, 0))
        a = report["records"]["nominal_one_step"]
        self.assertEqual((a["x_errors"], a["s_fixed"], a["s_diff"]), (0, 3, 3))
        self.assertEqual(a["by_channel"]["S1"]["s_prior"], 3)
