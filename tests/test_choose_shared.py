"""End-to-end checks for selection on synthetic grouped development data."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from itertools import permutations, product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from examples import choose_shared as selector
from portswitch_sr.compact import compact_export
from portswitch_sr.physics import predict


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class TestChooseShared(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dev = self.root / "development.npz"
        self.out = self.root / "new"
        self.names = ["G1", "io_prev", "vce1_prev", "s1_prev"]
        # Each group starts with a different recorded state.
        self.on = np.array([1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1], dtype=np.int8)
        self.group = np.repeat([2, 7], 6)
        self.x = np.column_stack([1-self.on, self.on*2-1, np.ones(12), self.on])
        self.save()
        self.trigger = ["gt", "io_prev", 0]
        self.base = self.model("ref", ["and", self.trigger, ["gt", "vce1_prev", 0]])
        self.short = self.model("short", self.trigger)

    def save(self, errors=0):
        y = self.on.copy()
        y[:errors] = 1-y[:errors]
        np.savez(self.dev, X=self.x, y=-y[:, None], group=self.group,
                 channels=["S1"], names=self.names)

    def model(self, name, rule, **metadata):
        p = self.root / (name + ".json")
        model = dict(inputs=self.names, channels=["S1"], rules=[rule], **metadata)
        p.write_bytes((json.dumps(model, indent=2) + "\n").encode())
        return p

    def run_pair(self, *candidates):
        return selector.run(self.dev, self.base, self.out, candidates)

    def test_cli_exact_bytes_hashes_all_formats_and_no_overwrite(self):
        files = (self.dev, self.base, self.short)
        before = {p: p.read_bytes() for p in files}
        args = [str(p) for p in (self.dev, self.base, self.out, self.short)]
        stream = StringIO()
        with redirect_stdout(stream):
            selector.main(args)
        selected = self.out / "model.json"
        report_path = self.out / "report.json"
        report = json.loads(report_path.read_bytes())
        self.assertIn(digest(self.short), stream.getvalue())
        self.assertEqual(report["selected_sha256"], digest(self.short))
        self.assertEqual(selected.read_bytes(), before[self.short])
        self.assertEqual(report["development_sha256"], digest(self.dev))
        self.assertEqual(report["reference"]["sha256"], digest(self.base))
        self.assertEqual(report["reference"]["ops"], 3)
        item, = report["candidates"]
        self.assertEqual(item["ops"], 1)
        self.assertEqual(item["sha256"], digest(self.short))
        self.assertEqual(item["decision"], dict(eligible=True, reasons=[]))
        modes = ("one_step", "feedback")
        formats = ("nominal", "fp32", "fp16", "sig4", "voltage32", "current32")
        self.assertEqual(set(item["records"]), {f"{a}_{b}" for a, b in product(formats, modes)})
        for record in item["records"].values():
            self.assertEqual(record["labels"], 12)
            self.assertEqual(record["s_diff"], 0)
            self.assertEqual(record["prior_hash"], record["trial_hash"])
            self.assertEqual(record["trial_hash"], sha256(self.on.tobytes()).hexdigest())
            self.assertEqual(record["input_hash"], sha256(self.x.tobytes()).hexdigest())
            self.assertEqual(set(record["by_group"]), {"2", "7"})
            for group in record["by_group"].values():
                ch = group["by_channel"]["S1"]
                self.assertEqual((ch["labels"], ch["regressed"], ch["fixed"]), (6, 0, 0))
        before.update({p: p.read_bytes() for p in (selected, report_path)})
        with self.assertRaises(FileExistsError):
            self.run_pair(self.short)
        self.assertEqual({p: p.read_bytes() for p in before}, before)

    def test_shared_size_and_source_match_factored_export(self):
        # The two strict order tests share both a negation and a comparison.
        a, b = "ice1_prev", "io_prev"
        model = dict(inputs=[a, b], channels=["S1", "S2"],
                     rules=[["gt", ["mul", -1, a], b], ["gt", ["mul", -1, b], a]])
        original = deepcopy(model)
        graph, source, stats = selector.shared(model)
        folder = self.root / "factored"
        exported = compact_export(model, folder, factor=True)
        self.assertEqual(model, original)
        self.assertEqual((exported["before"], exported["after"], stats["ops"]), (4, 2, 2))
        self.assertEqual(json.loads((folder / "model.json").read_bytes()), graph)
        self.assertEqual((folder / "model.c").read_text(encoding="ascii"), source)
        self.assertEqual(stats["source_bytes"], len(source.encode("ascii")))
        self.assertEqual(stats["source_sha256"], sha256(source.encode("ascii")).hexdigest())
        values = [-1., -0., 0., 1., np.nextafter(1., 2.)]
        rows = np.array(list(product(values, repeat=2)))
        expected = (-rows[:, 0] > rows[:, 1]).astype(np.int8)
        np.testing.assert_array_equal(predict(graph, rows), np.column_stack([expected, expected]))

    def test_nine_versus_ten_errors_aggregated_across_groups(self):
        for n in (9, 10):
            self.save(errors=n)
            self.out = self.root / str(n)
            report = self.run_pair(self.short)
            candidate, = report["candidates"]
            for row in candidate["records"].values():
                self.assertEqual(row["false_on"]+row["false_off"], n)
                self.assertLess(max(g["x_errors"] for g in row["by_group"].values()), 10)
            self.assertEqual(candidate["decision"]["reasons"], [] if n == 9 else ["over_limit"])
            expected = self.short if n == 9 else self.base
            self.assertEqual(report["selected_sha256"], digest(expected))
            self.assertEqual((self.out / "model.json").read_bytes(), expected.read_bytes())

    def test_equal_x_not_enough_if_paths_or_positions_change(self):
        self.save(errors=6)
        paths = self.model("paths", ["where", self.trigger, 2, 0])
        shifted = self.model("shifted", "G1")
        result = self.run_pair(paths, shifted)
        self.assertEqual(result["selected_sha256"], digest(self.base))
        first, second = result["candidates"]
        for item in (first, second):
            self.assertEqual(item["decision"]["reasons"], ["different_states"])
            for r in item["records"].values():
                self.assertEqual((r["baseline_x_errors"], r["x_errors"]), (6, 6))
                self.assertNotEqual(r["prior_hash"], r["trial_hash"])
        self.assertEqual(first["records"]["nominal_one_step"]["s_diff"], 6)
        row = second["records"]["nominal_one_step"]
        self.assertEqual((row["fixed"], row["regressed"], row["s_diff"]), (6, 6, 12))

    def test_feedback_can_fail_when_one_step_is_exact(self):
        memory = self.model("memory", "s1_prev")
        result = self.run_pair(memory)
        item, = result["candidates"]
        self.assertEqual(item["decision"]["reasons"], ["different_states"])
        self.assertEqual(item["records"]["nominal_one_step"]["s_diff"], 0)
        row = item["records"]["nominal_feedback"]
        expected = np.repeat(self.on[[0, 6]], 6)
        self.assertEqual(row["trial_hash"], sha256(expected.tobytes()).hexdigest())
        self.assertEqual(row["s_diff"], int(np.count_nonzero(self.on != expected)))

    def test_half_precision_change_blocks_otherwise_exact_candidate(self):
        self.x[0, 2] = 2.**-30
        self.save()
        item, = self.run_pair(self.short)["candidates"]
        self.assertEqual(item["decision"]["reasons"], ["different_states"])
        for key, row in item["records"].items():
            self.assertEqual(row["s_diff"], int(key.startswith("fp16_")))

    def test_pressure_errors_do_not_change_nominal_count(self):
        self.on[:] = 1
        self.x[:, 1] = 2.**-30
        self.save()
        item, = self.run_pair(self.short)["candidates"]
        self.assertTrue(item["decision"]["eligible"])
        self.assertEqual(item["records"]["nominal_feedback"]["x_errors"], 0)
        self.assertEqual(item["records"]["fp16_feedback"]["x_errors"], 12)
        self.assertEqual(item["records"]["fp16_feedback"]["s_diff"], 0)

    def test_stable_choice_with_equal_graph_and_source(self):
        twin = self.model("other", self.trigger, note="other fit")
        expected = min(digest(twin), digest(self.short))
        for i, order in enumerate(permutations([self.short, twin])):
            self.out = self.root / str(i)
            self.assertEqual(self.run_pair(*order)["selected_sha256"], expected)
            self.assertEqual(digest(self.out / "model.json"), expected)
        def row(ops, length, key, eligible=True):
            return dict(ops=ops, source_bytes=length, sha256=key, decision=dict(eligible=eligible))
        records = [row(0, 1, "a", False), row(2, 1, "b"), row(1, 4, "c"), row(1, 2, "d")]
        for order in permutations(records):
            self.assertEqual(selector.choose(order), "d")
        self.assertIsNone(selector.choose(records[:1]))

    def test_unchanged_size_and_invalid_decision_inputs(self):
        equivalent = self.model("same", json.loads(self.base.read_bytes())["rules"][0], version=2)
        trial, = self.run_pair(equivalent)["candidates"]
        self.assertEqual(trial["decision"]["reasons"], ["no_reduction"])
        records = {(f, m): trial["records"][f"{f}_{m}"]
                   for f, m in product(selector.FORMATS, selector.MODES)}
        for n in (-1, False, 1.5):
            with self.assertRaises(ValueError):
                selector.decision(records, 3, n)
        key = ("current32", "feedback")
        incomplete = records.copy()
        incomplete.pop(key)
        with self.assertRaises(ValueError):
            selector.decision(incomplete, 3, 1)
        for changes in (dict(labels=11), dict(false_off=1), dict(s_diff=-1),
                        dict(fixed=1), dict(x_errors=False), dict(regressed=2)):
            bad = deepcopy(records)
            bad[key].update(changes)
            with self.assertRaises(ValueError):
                selector.decision(bad, 3, 1)

    def test_repeated_invalid_and_unaligned_models_leave_no_output(self):
        broken = self.root / "invalid.json"
        malformed = json.loads(self.short.read_bytes())
        malformed["inputs"].reverse()
        broken.write_text(json.dumps(malformed), encoding="utf8")
        bad_op = self.model("operator", ["missing", "io_prev"])
        bad_state = self.model("state", 3)
        for candidates in ([], [self.short, self.short], [self.base],
                           [self.short, broken], [bad_op], [bad_state]):
            with self.assertRaises(ValueError):
                self.run_pair(*candidates)
            self.assertFalse(self.out.exists())
        self.group[0] = 7
        self.save()
        with self.assertRaises(ValueError):
            self.run_pair(self.short)
        self.assertFalse(self.out.exists())

    def test_malformed_json_rejected_in_both_roles(self):
        raw = self.short.read_text(encoding="utf8").rstrip()[:-1]
        invalid = self.root / "invalid.json"
        for suffix in (',"rules":[0]}', ',"meta":{"x":1,"x":2}}',
                       ',"meta":NaN}', ',"meta":Infinity}', ',"meta":-Infinity}',
                       ',"meta":1e999}', ',"meta":-1e999}'):
            invalid.write_text(raw+suffix, encoding="utf8")
            for ref, candidate in [(invalid, self.short), (self.base, invalid)]:
                with self.assertRaises(ValueError):
                    selector.run(self.dev, ref, self.out, [candidate])
                self.assertFalse(self.out.exists())
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            selector.main([str(p) for p in (self.dev, self.base, self.out, invalid)])
        self.assertFalse(self.out.exists())

    def test_development_mutation_aborts_before_output(self):
        real = selector.paired_scores

        def changed(*args):
            result = real(*args)
            self.save(errors=1)
            return result

        with patch.object(selector, "paired_scores", changed), self.assertRaises(ValueError):
            self.run_pair(self.short)
        self.assertFalse(self.out.exists())
