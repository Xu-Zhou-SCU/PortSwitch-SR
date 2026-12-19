"""Unit checks for the fixed-trajectory comparison diagnostic."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.port_contrasts import audit, main, port_classes
from portswitch_sr.comparison_bound import comparison_bound
from portswitch_sr.physics import Trace


def synthetic():
    electrical = ["io", "Udcp1", "Udcn1", "vce1", "vce2", "ice1", "ice2"]
    names = ["G1", "G2", "G1_prev", "G2_prev", "s1_prev", "s2_prev"]
    names += [a+b for b in ("_prev", "_prev2") for a in electrical]
    x = np.zeros((6, len(names)))
    for lag in ("_prev", "_prev2"):
        for k, value in zip(electrical, (8, 12, 12, 0, 0, 5, 2)):
            x[:, names.index(k+lag)] = value
        x[3:, names.index("ice1"+lag)] = 7
    y = np.zeros((len(x), 2), dtype=np.int8)
    y[3:, 0] = 1
    return Trace(x, names, y, ["S1", "S2"], np.repeat([0, 1], 3))


class PortContrastTests(unittest.TestCase):
    def test_pool_groups_and_no_target_input(self):
        data = synthetic()
        pred = np.zeros_like(data.y)
        x, y = data.X.copy(), data.y.copy()
        results = audit(data, pred)
        self.assertEqual(results["B"], comparison_bound(data, pred))
        self.assertEqual(results["B"]["minimum_x"], 3)
        self.assertEqual(results["B"]["new_if_fix_all"], 3)
        self.assertEqual([g["minimum_x"] for g in results["B"]["by_group"].values()], [0, 0])
        self.assertEqual(results["K"]["minimum_x"], 0)
        self.assertEqual(results["K"]["fixable_without_regression"], 3)
        self.assertEqual(results["U"]["minimum_x"], 0)
        for report in results.values():
            self.assertEqual(report["x_errors"], 3)
            self.assertEqual(report["false_on"], 0)
            self.assertEqual(report["false_off"], 3)
        np.testing.assert_array_equal(x, data.X)
        np.testing.assert_array_equal(y, data.y)
        np.testing.assert_array_equal(pred, np.zeros_like(data.y))
        a = port_classes(data)
        b = port_classes(replace(data, y=1-y))
        for key in a:
            np.testing.assert_array_equal(a[key][1], b[key][1])

    def test_orbit_and_unit_changes(self):
        data = synthetic()
        rng = np.random.default_rng(42)
        x = data.X.copy()
        x[:, 6:] = rng.integers(-2, 3, x[:, 6:].shape)
        x[1] = x[0]
        x[-1] = 0
        a = port_classes(replace(data, X=x))
        z = x.copy()
        for lag in ("_prev", "_prev2"):
            for prefix in ("ice", "vce"):
                i, j = [data.names.index(prefix+k+lag) for k in ("1", "2")]
                z[:, [i, j]] = x[:, [j, i]]
            i, j = [data.names.index(k+lag) for k in ("Udcp1", "Udcn1")]
            z[:, [i, j]] = x[:, [j, i]]
            z[:, data.names.index("io"+lag)] *= -1
        for i, k in enumerate(data.names[6:], 6):
            z[:, i] *= 2 if k.startswith(("io", "ice")) else 0.125
        b = port_classes(replace(data, X=z))
        self.assertEqual(set(a), set("DRPMK"))
        for key in a:
            self.assertEqual(a[key][0], b[key][0])
            def same(ids):
                return np.all(ids[:, None, :] == ids[None, :, :], axis=2)
            np.testing.assert_array_equal(same(a[key][1]), same(b[key][1]))

    def test_feedback_uses_previous_prediction_and_resets(self):
        data = synthetic()
        pred = np.array([[1, 0], [2, 0], [0, 2], [2, 1], [1, 0], [0, 0]])
        expected = data.X.copy()
        expected[[1, 2, 4, 5], 4:6] = pred[[0, 1, 3, 4]]
        got = audit(data, pred, feedback=True)
        self.assertEqual(got, audit(replace(data, X=expected), pred))
        self.assertFalse(data.X[:, 4:6].any())
        with self.assertRaises(ValueError):
            audit(replace(data, group=np.arange(6) % 2), pred, feedback=True)

    def test_invalid_predictions_and_histories(self):
        data = synthetic()
        for states in (data.y[:-1], data.y+3, np.full_like(data.X, np.nan)):
            with self.assertRaises(ValueError):
                audit(data, states)
        with self.assertRaises(ValueError):
            audit(replace(data, X=data.X[:, :-1], names=data.names[:-1]), data.y)
        for value in (np.nan, np.inf):
            bad = data.X.copy()
            bad[:, -1] = value
            with self.assertRaises(ValueError):
                port_classes(replace(data, X=bad))

    def test_cli_no_overwrite(self):
        data = synthetic()
        with tempfile.TemporaryDirectory() as folder:
            paths = [str(Path(folder)/p) for p in ("a.npz", "s.npy", "out.json")]
            np.savez(paths[0], X=data.X, names=data.names, channels=data.channels,
                     group=data.group, y=-data.y)
            np.save(paths[1], np.zeros_like(data.y))
            main(paths+["--feedback"])
            result = json.loads(Path(paths[2]).read_bytes())
            self.assertTrue(result["feedback"])
            self.assertEqual(result["comparisons"]["K"]["x_errors"], 3)
            with self.assertRaises(FileExistsError):
                main(paths)
