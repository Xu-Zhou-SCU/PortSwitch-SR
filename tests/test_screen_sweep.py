"""Small grouped development sweeps with deliberately conflicting outer labels."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from examples import screen_sweep as screen


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class TestScreenSweep(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.dev = root / "development.npz"
        self.plan_path = root / "plan.json"
        self.cv = root / "sweep"
        self.cv.mkdir()
        self.out = root / "screened"
        self.args = self.dev, self.plan_path, self.cv, self.out
        self.plan = dict(seeds=[17, 31], families=[[0, 2], [1]],
                         common=dict(iterations=0, steps=0, tune=False),
                         methods=dict(base={}, compact=dict(width=2)))
        write(self.plan_path, self.plan)
        self.names = ["G1", "G1_prev", "vce1_prev", "vce1_prev2", "ice1_prev", "ice1_prev2"]
        groups = np.repeat([0, 1, 2], [3, 8, 3])
        x = np.ones((len(groups), len(self.names)))
        x[:, 1] = groups == 1
        np.savez(self.dev, X=x, names=self.names, channels=["S1"], group=groups,
                 y=-(groups == 1).astype(np.int8)[:, None])
        self.manifest = dict(plan=self.plan, train_sha256=digest(self.dev),
                             labels=len(groups), folds=self.plan["families"], jobs=8)
        write(self.cv / "manifest.json", self.manifest)
        self.results = []
        # Seed 17 always flips OFF to ON. Seed 31 starts with the correct rule.
        for seed, rules in [(17, (0, "G1")), (31, ("G1_prev", 0))]:
            for fold, ids in enumerate(self.plan["families"]):
                for name, rule in zip(("base", "compact"), rules):
                    folder = self.cv / f"{name}-{seed}-{fold}"
                    folder.mkdir()
                    job = dict(name=name, seed=seed, fold=fold)
                    cfg = {**self.plan["common"], **self.plan["methods"][name]}
                    write(folder / "start.json", dict(**job, config=cfg, validation_groups=ids))
                    model = folder / "model.json"
                    write(model, dict(inputs=self.names, channels=["S1"], rules=[rule]))
                    # Stored scores favor base even where compact wins in training.
                    score = dict(x_errors=int(name == "compact"))
                    result = dict(**job, groups=ids, model_sha256=digest(model),
                                  one_step=score, feedback=score)
                    write(folder / "result.json", result)
                    self.results.append(result)
        self.summary = self.cv / "summary.json"
        write(self.summary, dict(results=self.results[::-1], failures=[]))

    def test_freeze_before_outer_replay_and_report_each_seed(self):
        frozen = self.out / "choices.json"
        report = self.out / "report.json"
        compare, paired = screen.compare, screen.paired_scores
        training, validation = [], []

        def choose(base, compact, data):
            self.assertFalse(frozen.exists())
            self.assertFalse(validation)
            training.append(np.unique(data.group).tolist())
            return compare(base, compact, data)

        def score(base, compact, data):
            self.assertFalse(report.exists())
            self.assertEqual(len(read(frozen)["choices"]), 4)
            validation.append(np.unique(data.group).tolist())
            return paired(base, compact, data)

        with patch.object(screen, "compare", choose), patch.object(screen, "paired_scores", score):
            result = screen.run(*self.args)
        self.assertEqual(training, [[1], [0, 2]] * 2)
        self.assertEqual(validation, [[0, 2], [1]] * 2)
        self.assertEqual(read(report), result)
        self.assertEqual(result["choices_sha256"], digest(frozen))
        self.assertEqual(result["development_sha256"], digest(self.dev))
        self.assertEqual(result["scope"], "development_grouped_cv")
        choices = read(frozen)
        self.assertEqual(choices["development_sha256"], digest(self.dev))
        self.assertEqual(choices["plan"], self.plan)
        self.assertEqual([r["selected"] for r in choices["choices"]],
                         ["compact", "base", "base", "base"])
        formats = ("nominal", "fp32", "fp16", "sig4", "current32", "voltage32")
        cases = set(product(formats, ("one_step", "feedback")))
        keys = {f"{fmt}_{mode}" for fmt, mode in cases}
        for i, row in enumerate(choices["choices"]):
            self.assertEqual(row["training_groups"], training[i])
            self.assertEqual(row["validation_groups"], validation[i])
            self.assertEqual(set(row["training"]), keys)
            for name in ("base", "compact"):
                job = self.cv / f"{name}-{row['seed']}-{row['fold']}"
                self.assertEqual(row["models"][name], digest(job / "model.json"))
        self.assertEqual([r["seed"] for r in result["results"]], [17, 31])
        # The first fold chooses compact even though base is better outside.
        # The second keeps base even though compact would fix all eight errors.
        # Averaging the two seeds would turn the 14-error failure into 7.
        expected = {(17, "compact"): (8, 6, 0, 8, 6, "tolerance"),
                    (17, "screened"): (8, 6, 8, 0, 6, "over"),
                    (31, "compact"): (0, 0, 8, 0, 8, "tolerance"),
                    (31, "screened"): (0, 0, 0, 0, 0, "zero")}
        for entry in result["results"]:
            self.assertEqual([r["groups"] for r in entry["folds"]], self.plan["families"])
            for fold in entry["folds"]:
                self.assertEqual(set(fold["validation"]), keys)
            totals = entry["totals"]
            self.assertEqual(len(totals), 24)
            self.assertEqual({(r["precision"], r["mode"], r["method"]) for r in totals},
                             {(*case, m) for case in cases for m in ("screened", "compact")})
            for r in totals:
                old, on, off, fixed, added, grade = expected[entry["seed"], r["method"]]
                self.assertEqual((r["labels"], r["baseline_x_errors"], r["s_prior"]), (14, old, old))
                self.assertEqual((r["false_on"], r["false_off"], r["fixed"], r["regressed"]),
                                 (on, off, fixed, added))
                self.assertEqual((r["x_errors"], r["s_errors"], r["status"]), (on+off, on+off, grade))
        snapshot = frozen.read_bytes(), report.read_bytes()
        with self.assertRaises(FileExistsError):
            screen.run(*self.args)
        self.assertEqual(snapshot, (frozen.read_bytes(), report.read_bytes()))

    def test_incomplete_duplicate_failed_or_changed_results(self):
        rows = self.results
        for altered, failures in [(rows[:-1], []), (rows[:-1]+[rows[0]], []),
                                  (rows, ["failed"]), (rows[:-1]+[dict(rows[-1], seed=99)], []),
                                  (rows[:-1]+[dict(rows[-1], groups=[0])], [])]:
            with self.subTest(last=altered[-1], failures=failures):
                write(self.summary, dict(results=altered, failures=failures))
                with self.assertRaises(ValueError):
                    screen.run(*self.args)
                self.assertFalse(self.out.exists())

    def test_wrong_trace_plan_or_fold_coverage(self):
        for change in [dict(train_sha256="bad"), dict(plan={}), dict(folds=[[0], [1, 2]]),
                       dict(labels=13), dict(jobs=7)]:
            with self.subTest(change=change):
                write(self.cv / "manifest.json", {**self.manifest, **change})
                with self.assertRaises(ValueError):
                    screen.run(*self.args)
                self.assertFalse(self.out.exists())

    def test_start_record_must_match_fold_and_settings(self):
        path = self.cv / "base-17-0" / "start.json"
        start = read(path)
        for i, change in enumerate([dict(validation_groups=[1]), dict(seed=31), dict(config={})]):
            with self.subTest(change=change):
                write(path, {**start, **change})
                target = self.out.with_name(f"out{i}")
                with self.assertRaises(ValueError):
                    screen.run(*self.args[:3], target)
                self.assertFalse((target / "choices.json").exists())
                self.assertFalse((target / "report.json").exists())

    def test_model_digest_covers_raw_bytes(self):
        path = self.cv / "compact-17-0" / "model.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            screen.run(*self.args)
        self.assertFalse((self.out / "choices.json").exists())
        self.assertFalse((self.out / "report.json").exists())

    def check_change_during_validation(self, change):
        # Change the file after all choices and their digest have been frozen.
        # The real paired replay is covered above. Keep these fault cases small.
        decision = dict(decision=dict(use_trial=False), prior_ops=0, trial_ops=0, records={})
        frozen = self.out / "choices.json"
        calls = []

        def score(base, compact, data):
            if not calls:
                self.assertTrue(frozen.is_file())
                change(frozen)
            calls.append(data.y.size)
            counts = dict.fromkeys(screen.FIELDS, 0)
            counts["labels"] = data.y.size
            return [], dict.fromkeys(product(screen.FORMATS, screen.MODES), counts)

        with (patch.object(screen, "compare", return_value=decision),
              patch.object(screen, "paired_scores", score),
              self.assertRaisesRegex(ValueError, "changed")):
            screen.run(*self.args)
        self.assertTrue(calls)
        self.assertFalse((self.out / "report.json").exists())

    def test_replacing_model_and_its_result_digest_does_not_replace_frozen_fit(self):
        def replace_next_fit(_):
            job = self.cv / "compact-17-1"
            model = job / "model.json"
            write(model, dict(read(model), rules=[1]))
            record = job / "result.json"
            write(record, dict(read(record), model_sha256=digest(model)))

        self.check_change_during_validation(replace_next_fit)

    def test_frozen_choices_must_remain_byte_identical(self):
        self.check_change_during_validation(lambda path: path.write_bytes(path.read_bytes()+b" "))

    def test_development_input_must_remain_byte_identical(self):
        self.check_change_during_validation(lambda _: self.dev.write_bytes(self.dev.read_bytes()+b" "))

    def test_inconsistent_or_incomplete_paired_counts_are_rejected(self):
        zero = dict.fromkeys(screen.FIELDS, 0)
        zero["labels"] = 14
        for field in ("labels", "x_errors", "fixed", "baseline_false_on", "false_on"):
            with self.subTest(field=field):
                rows = {f"{fmt}_{mode}": zero.copy()
                        for fmt, mode in product(screen.FORMATS, screen.MODES)}
                rows["fp16_feedback"][field] += 1
                with self.assertRaises(ValueError):
                    screen._aggregate([dict(selected="base", validation=rows)], 14)
