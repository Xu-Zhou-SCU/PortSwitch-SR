import csv
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.prepare_vsc import read_trace
from portswitch_sr.branch_audit import audit, compare
from portswitch_sr.physics import Trace


class TestBranchAudit(unittest.TestCase):
    def trace(self):
        state = np.tile([0., 1., 2.], 4)
        current = np.arange(len(state), dtype=float)
        voltage = current * np.choose(state.astype(int), [1e5, 2., .25]) + .125
        return Trace(np.column_stack((state, current, voltage, np.full(len(state), .125))),
                     ["s1_prev", "ice1_prev", "vce1_prev", "vfvd"],
                     np.roll(state, -1).astype(np.int8)[:, None], ["S1"],
                     np.zeros(len(state), dtype=int), np.arange(len(state))*1e-5)

    def test_separate_state_and_intercept(self):
        trace = self.trace()
        before = trace.X.copy()
        rows = audit(trace)
        np.testing.assert_array_equal(trace.X, before)
        self.assertEqual([r["count"] for r in rows], [4, 4, 4])
        np.testing.assert_allclose([r["slope"] for r in rows], [1e5, 2., .25])
        np.testing.assert_allclose([r["intercept"] for r in rows], .125)
        self.assertEqual(rows[0]["dt_seconds"], 1e-5)

    def test_missing_and_unobservable(self):
        trace = self.trace()
        trace.X[:, 1] = 1.
        trace.X[:10, 0] = 0.
        trace.y[:-1, 0] = trace.X[1:, 0]
        rows = audit(trace)
        self.assertEqual(rows[0]["status"], "constant_current")
        self.assertEqual(rows[1]["status"], "insufficient")
        self.assertTrue(all(row["slope"] is None for row in rows))

    def test_compare_across_steps_and_group_numbers(self):
        source = self.trace()
        target = replace(self.trace(), time=source.time/2, group=source.group+17)
        target.X[:, 2] *= 3
        a, b = audit(source), audit(target)
        result = compare(b, reversed(a))
        np.testing.assert_allclose([r["slope_ratio"] for r in result], 3.)
        self.assertEqual(result[0]["reference_dt_seconds"], 1e-5)
        self.assertEqual(result[0]["dt_seconds"], 5e-6)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            compare(b, a + a)
        a[0]["vfvd"] = 0.
        a[1].update(slope=None, status="insufficient")
        a[2]["slope"] = 0.
        result = compare(b, a)
        self.assertEqual([r["comparison"] for r in result],
                         ["unmatched", "unobserved", "zero_reference"])
        self.assertTrue(all(r["slope_ratio"] is None for r in result))

    def test_alignment_and_groups(self):
        for k in (0, 3):
            trace = self.trace()
            trace.X[1, k] += 1.
            with self.assertRaises(ValueError):
                audit(trace)
        trace = self.trace()
        trace.group[5] = 1
        with self.assertRaises(ValueError):
            audit(trace)
        trace = replace(self.trace(), time=None)
        with self.assertRaises(ValueError):
            audit(trace)

    def test_cumulative_upper_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "record.csv"
            pairs = [(1, 4), (3, 6), (5, 2)]
            signals = {"Udc": 1.}
            for j in range(1, 7):
                signals.update({f"G{j}": 1, f"S{j}_TRUE": 2, f"X{j}_TRUE": 1,
                                f"v{j}": .5, f"i_ce{j}": j})
            for j, k in pairs:
                signals[f"i_o_{j}{k}"] = j - k

            def read(cumulative):
                with p.open("w", newline="", encoding="utf-8") as out:
                    writer = csv.writer(out)
                    writer.writerow(f"{key}:0:{suffix}" for key in signals for suffix in ("x", "y"))
                    for t in range(8):
                        writer.writerow(v for item in signals.values() for v in (t*5e-5, item))
                return read_trace(p, 0., 0, cumulative_upper=cumulative)

            direct = read(False)
            with self.assertRaisesRegex(ValueError, "current orientation"):
                read(True)
            signals.update(i_ce3=4., i_ce5=9.)
            with self.assertRaisesRegex(ValueError, "current orientation"):
                read(False)
            rebuilt = read(True)
            for key in direct:
                np.testing.assert_array_equal(direct[key], rebuilt[key])
            signals["v6"] += .01
            with self.assertRaisesRegex(ValueError, "voltage sum"):
                read(True)


if __name__ == "__main__":
    unittest.main()
