import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from portswitch_sr.__main__ import main
from portswitch_sr.physics import Trace
from portswitch_sr.sweep import _check_scores, _settings, _summarize, run


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TestSweep(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "train.npz"
        self.out = self.root / "out"
        self.plan = dict(seeds=[17], common=dict(iterations=0, steps=0, tune=False),
                         methods=dict(base={}))
        self.inputs()

    def inputs(self, targets=(-1, -1), ids=None):
        # Constant ports make intentionally conflicting groups impossible to fit together.
        y = np.repeat(targets, 24).reshape(-1, 1)
        if ids is None:
            ids = np.repeat(np.arange(len(targets)), 24)
        np.savez(self.data, X=np.zeros((len(y), 5)), y=y, group=ids, channels=["S1"],
                 names=["G1", "vce1_prev", "vce1_prev2", "ice1_prev", "ice1_prev2"])

    def cli(self, *flags):
        plan = self.root / "plan.json"
        plan.write_text(json.dumps(self.plan), encoding="utf-8")
        return subprocess.run([sys.executable, "-B", "-m", "portswitch_sr", "sweep",
                               str(self.data), "--plan", str(plan), "--out", str(self.out),
                               "--workers", "2", *flags], cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, text=True, timeout=90)

    def test_parallel_cli_paired_seeds_and_whole_families(self):
        self.inputs((-1, -1, -1))
        self.plan.update(seeds=[17, 18], families=[[0, 2], [1]],
                         methods={"base": {}, "wide": {"width": 9}})
        result = self.cli("--require-zero-x")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("X errors 0/0 S errors 0/0", result.stdout)
        manifest = read(self.out / "manifest.json")
        self.assertEqual((manifest["workers"], manifest["jobs"]), (2, 8))
        summary = read(self.out / "summary.json")
        self.assertEqual(summary["failures"], [])
        self.assertEqual(len(summary["results"]), 8)
        for r in summary["results"]:
            groups = self.plan["families"][r["fold"]]
            self.assertEqual(set(r["feedback"]["by_group"]), set(map(str, groups)))
            dest = self.out / f"{r['name']}-{r['seed']}-{r['fold']}"
            self.assertEqual(read(dest / "start.json")["validation_groups"], groups)
            count = read(dest / "archive.json")["S1.on"]
            self.assertEqual(count["fit"] + count["validation"], (3 - len(groups)) * 24)
            self.assertEqual(np.load(dest / "prediction.npy").shape, (len(groups) * 24, 1))
            self.assertNotEqual(r["pid"], os.getpid())
        for row in summary["methods"]:
            self.assertEqual(row["x_status"], "zero_on_measured_cv")
            self.assertEqual((row["runs"], row["total"], row["labels"]), (4, 4, 144))
        self.assertEqual(self.cli().returncode, 2)  # an existing directory is immutable
        self.assertEqual(read(self.out / "summary.json"), summary)

    def test_nonzero_strict_exit_and_no_validation_labels_in_fit(self):
        self.inputs((0, -1))
        result = self.cli("--require-zero-x")
        self.assertEqual(result.returncode, 1, result.stderr)
        summary = read(self.out / "summary.json")
        self.assertEqual(summary["methods"][0]["x_status"], "nonzero")
        for key in ("one_step_x_errors", "feedback_x_errors"):
            self.assertEqual(summary["methods"][0][key], 48)
        # Replacing all outer labels must leave that fold's learned model unchanged.
        self.inputs((-1, -1))
        with contextlib.redirect_stdout(io.StringIO()):
            other = run(self.data, self.plan, self.root / "other", 1)
        self.assertEqual(other[0]["model_sha256"], summary["results"][0]["model_sha256"])
        self.assertNotEqual(other[1]["model_sha256"], summary["results"][1]["model_sha256"])

    def test_missing_or_failed_results_never_meet_the_constraint(self):
        saved = os.environ.get("OMP_NUM_THREADS")
        with (patch("portswitch_sr.sweep._trial", int), contextlib.redirect_stdout(io.StringIO()),
              self.assertRaises(RuntimeError)):
            run(self.data, self.plan, self.out, 2)
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), saved)
        summary = read(self.out / "summary.json")
        self.assertEqual(len(summary["failures"]), 2)
        self.assertEqual(summary["methods"][0]["x_status"], "incomplete")
        self.assertIsNone(summary["methods"][0]["feedback_x_errors"])
        self.assertEqual(len(list(self.out.glob("*.error.txt"))), 2)

    def test_paired_counts_and_x_first_ordering(self):
        def scores(x, s):
            counts = dict(x_errors=x, s_errors=s, labels=100)
            return {**counts, "by_group": {"0": counts}}

        methods = ["feedback_error", "one_step_error", "missing", "ok"]
        rows = [dict(name=name, seed=11, fold=fold, nodes=4,
                     one_step=scores(int(name == "one_step_error"), 9 if name == "ok" else 1),
                     feedback=scores(int(name == "feedback_error"), 9 if name == "ok" else 1))
                for name in methods for fold in range(1 if name == "missing" else 2)]
        result = _summarize(rows, methods, [11], [[0], [1]])
        self.assertEqual(result[0]["name"], "ok")
        self.assertEqual([r["x_status"] for r in result],
                         ["zero_on_measured_cv", "nonzero", "nonzero", "incomplete"])
        for invalid in (None, False, -1, 1.5):
            bad = scores(0, 0)
            bad["x_errors"] = invalid
            with self.assertRaises(ValueError):
                _check_scores(bad, {"0": 100})
        with self.assertRaises(ValueError):
            _check_scores(scores(0, 0), {"0": 99})
        with self.assertRaises(ValueError):
            _check_scores(scores(0, 0), {"1": 100})
        with self.assertRaises(ValueError):
            _check_scores({**scores(1, 2), "x_errors": 0}, {"0": 100})

    def test_x_limited_requires_a_boolean_and_blocked_mode(self):
        data = Trace.read(self.data)
        for options in ({"x_limited": True}, {"x_blocked": True, "x_limited": 1},
                        {"x_blocked": False, "x_limited": True}, {"x_blocked": 1}):
            with self.assertRaises(ValueError):
                _settings(data, {**self.plan, "methods": {"guard": options}})
        plan = {**self.plan, "common": {"x_blocked": True}, "methods": {"guard": {"x_limited": True}}}
        methods, _ = _settings(data, plan)
        self.assertIs(methods["guard"]["x_limited"], True)

    def test_invalid_plans_and_interleaved_groups(self):
        for override in [
            {"unknown": True}, {"methods": {}}, {"methods": {"../m": {}}},
            {"methods": {"A": {}, "a": {}}}, {"seeds": [True]}, {"seeds": [0, 0]},
            {"seeds": [-1]}, {"seeds": [2**31]}, {"families": [[0], [0]]},
            {"families": [[0], []]}, {"families": [[0, 1]]}, {"families": [[False], [1]]},
            {"common": {"seed": 9}}, {"common": {"iterations": -1}}, {"common": {"gap": False}},
            {"common": {"fraction": 1}}, {"common": {"width": 0}}, {"common": {"unknown": 1}},
            {"common": {"parameters": {"alpha": [1, 1]}}}, {"common": {"symmetries": [{}]}},
        ]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                run(self.data, {**self.plan, **override}, self.out, 1)
        for n in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                run(self.data, self.plan, self.out, n)
        self.inputs(ids=np.tile([0, 1], 24))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            run(self.data, self.plan, self.out, 1)
        self.assertFalse(self.out.exists())

    def test_duplicate_json_keys_are_rejected(self):
        plan = self.root / "plan.json"
        plan.write_text('{"methods":{"a":{},"a":{}},"seeds":[0]}', encoding="utf-8")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main(["sweep", str(self.data), "--plan", str(plan), "--out", str(self.out)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("Duplicate", stderr.getvalue())
        self.assertFalse(self.out.exists())
