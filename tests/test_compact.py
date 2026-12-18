"""Compact export and paired-role regression cases using synthetic inputs only."""
from itertools import product
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from portswitch_sr.compact import _kernel, _tables, compact_export
from portswitch_sr.duality import orient, paired_atoms
from portswitch_sr.export import _graph
from portswitch_sr.physics import evaluate, predict
from portswitch_sr.search import permute
from portswitch_sr.simplify import simplify


def selector(x, low=0., mid=1., high=2.):
    return ["where", ["gt", x, 1.5], high, ["where", x, mid, low]]


def example(*rules):
    return dict(inputs=["a", "b"], channels=[f"S{i+1}" for i in range(len(rules))],
                rules=list(rules))


def vsc():
    path = Path(__file__).resolve().parents[1] / "desktop/models17/VSC.json"
    model = json.loads(path.read_text(encoding="utf8"))
    rng = np.random.default_rng(47)
    X = rng.normal(size=(128, len(model["inputs"])))
    for j, name in enumerate(model["inputs"]):
        if name.startswith(("G", "s")):
            X[:, j] = rng.integers(3 if name.startswith("s") else 2, size=len(X))
        elif name.startswith(("udc", "vfvd")):
            X[:, j] = np.abs(X[:, j])
    X[0] = 0.  # A fixed point in addition to the varying-state cases.
    return model, X


def signed_repeat():
    # The r0 and r1 states may compare equal while having opposite zero signs.
    bindings = [["r0", ["where", "gate", "x", 2.]]]
    for i in range(2):
        value = selector(f"r{i}", 2., 3., 4.)
        for _ in range(80):
            value = ["add", value, .125]
        bindings.append([f"r{i+1}", ["where", ["gt", value, 1.5], "y", 2.]])
    rule = ["or", ["signbit", "r2"], ["neg", selector("r2", 2., 3., 4.)]]
    return dict(format="portswitch-sr/2", inputs=["gate", "x", "y"], channels=["S1"],
                bindings=bindings, rules=[rule])


class TestDuality(unittest.TestCase):
    def test_reverse_after_permutation_at_all_lags(self):
        names = ["G1", "G2", "io1_prev", "io1_prev3", "io2_prev", "io2_prev3"]
        spec = dict(channels=[2, 1], ports={"io1": "io2", "io2": "io1"}, reverse=["io1"])
        mapping, order = permute(names, spec, 2)
        self.assertEqual(order, [2, 1])
        self.assertEqual(mapping["G1"], "G2")
        for lag in ("_prev", "_prev3"):
            self.assertEqual(mapping["io2"+lag], "io1"+lag)
            value = np.array([0., -0., 2., -3.])
            result = evaluate(mapping["io1"+lag], {"io2"+lag: value})
            np.testing.assert_array_equal(result, -value)
            np.testing.assert_array_equal(np.signbit(result), [True, False, True, False])
        self.assertEqual(orient({}, ["io_prev"], ["io"]), {"io_prev": ("mul", -1., "io_prev")})
        for invalid in ("io1", ["io1", "io1"], ["io3"], ["G1"], [1]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                orient({}, names, invalid)

    def test_bidirectional_atoms_and_missing_history(self):
        env = dict(G1=1., G2=0., vce1_prev=-3., vce2_prev=1., vce1_prev2=-10.,
                   vce2_prev2=0., ice1_prev=3., ice2_prev=-1., ice1_prev2=10., ice2_prev2=0.)
        orders = [[1, 2], [2, 1], [2, 1]]
        atoms = list(paired_atoms(env, orders))
        self.assertEqual(len(atoms), len(set(atoms)))
        # For voltage and current the extrapolated difference reverses sign.
        self.assertEqual([int(evaluate(atom, env)) for atom in atoms],
                         [1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1])
        self.assertFalse(any(evaluate(atom, dict.fromkeys(env, 0.)) for atom in atoms))
        del env["G2"], env["ice2_prev2"], env["vce1_prev"]
        remaining = list(paired_atoms(env, orders))
        self.assertEqual([int(evaluate(atom, env)) for atom in remaining], [1, 0, 1, 0])


class TestCompact(unittest.TestCase):
    def test_large_integer_constants_use_binary64(self):
        model = example(['gt', 2**53+1, 2**53])
        x = np.zeros((1, 2))
        np.testing.assert_array_equal(predict(model, x), [[0]])
        np.testing.assert_array_equal(predict(simplify(model), x), [[0]])

    def test_export_private_copy_and_new_directory_only(self):
        model, X = vsc()
        original = json.dumps(model)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "new"
            report = compact_export(model, dest)
            self.assertEqual(json.dumps(model), original)
            contents = {p.name: p.read_bytes() for p in dest.iterdir()}
            self.assertEqual(set(contents), {"model.c", "model.cpp", "model.py", "model.f90",
                                             "rules.tex", "rules.csv", "model.json", "complexity.json"})
            self.assertEqual(contents["model.c"], contents["model.cpp"])
            self.assertEqual(report, json.loads(contents["complexity.json"]))
            self.assertLessEqual(report["after"], report["before"])
            self.assertGreaterEqual(report["repeated_nodes"], 64)
            self.assertGreater(report["tables"], 0)
            reduced = json.loads(contents["model.json"])
            self.assertEqual(_kernel(reduced, fixed=False)[1]["repeated_nodes"], 0)
            self.assertEqual(_kernel(reduced, tables=False)[1]["tables"], 0)
            expected = predict(model, X)
            np.testing.assert_array_equal(predict(reduced, X), expected)
            step = runpy.run_path(str(dest / "model.py"))["step"]
            np.testing.assert_array_equal([step(row) for row in X], expected)
            for existing in (dest, Path(tmp)):
                with self.assertRaises(FileExistsError):
                    compact_export(example("a"), existing)
            self.assertEqual({p.name: p.read_bytes() for p in dest.iterdir()}, contents)
            for bad in (["unknown", "a"], ["add", "a"], ["gt", "a", float("inf")]):
                with self.assertRaises(ValueError):
                    compact_export(example(bad), dest / "bad")
                self.assertFalse((dest / "bad").exists())

    def test_ternary_pair_index_and_fallback(self):
        a, b = selector("a"), selector("b")
        index = ["add", ["mul", a, 3.], b]
        inverse = ["inv", ["sub", 9., index]]
        model = example(index, inverse, ["inv", a], ["mul", a, 1e308],
                        ["where", ["gt", "a", 1.5], 2., ["where", "b", 1., 0.]],
                        ["where", ["gt", "a", 1.4], 2., ["where", "a", 1., 0.]],
                        ["add", index, selector("c")])
        model["inputs"].append("c")
        nodes, outputs = _graph(model)
        tables = _tables(nodes)
        self.assertEqual(tables[outputs[0]][1], tuple(range(9)))
        self.assertEqual(tables[outputs[1]][1], tuple(1./i for i in range(9, 0, -1)))
        for i in outputs[2:]:
            self.assertNotIn(i, tables)
        self.assertIn("!isfinite", _kernel(model)[0])
        signed = example(["signbit", a], ["signbit", selector("a", -0.)])
        self.assertEqual(_kernel(signed)[1]["tables"], 2)

    def test_zero_polarity_guard(self):
        model = signed_repeat()
        for candidate in (model, simplify(model)):
            source, report = _kernel(candidate)
            self.assertGreaterEqual(report["repeated_nodes"], 64)
            self.assertTrue(any("if (" in line and "signbit(" in line and "==" in line
                                for line in source.splitlines()))


@unittest.skipUnless(shutil.which("gcc"), "gcc unavailable")
class TestCompactNative(unittest.TestCase):
    def check_native(self, source, model, X, invalid=()):
        tool = shutil.which("gcc")
        # Some MinGW linkers cannot read absolute non-ASCII search paths.
        relative = os.name == "nt" and not tool.isascii()
        with tempfile.TemporaryDirectory(dir=Path.cwd() if relative else None) as tmp:
            flags = []
            if relative:
                root = Path(tool).resolve().parents[1]
                paths = [*root.glob("lib/gcc/*/*"), *root.glob("*-w64-mingw32/lib"), root/"lib"]
                flags = ["-B"+Path(os.path.relpath(p, tmp)).as_posix()+"/" for p in paths]
                flags.append("-save-temps=obj")
            (Path(tmp) / "model.c").write_text(source, encoding="ascii")
            subprocess.run([tool, *flags, "-std=c99", "-O2", "-ffp-contract=off", "-shared",
                            "-fPIC", "model.c", "-o", "kernel.so", "-lm"], cwd=tmp, check=True)
            # The child releases the library before Windows removes the directory.
            program = """
import ctypes as ct
import json
import os
import sys
if os.name == 'nt':
    dll_dir = os.add_dll_directory(sys.argv[1])
lib = ct.CDLL(os.path.abspath('kernel.so'))
lib.step.argtypes = [ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)]
rows, width = json.load(sys.stdin)
out = []
for row in rows:
    states = (ct.c_int * width)()
    status = lib.step((ct.c_double * len(row))(*row), states)
    out.append(None if status else list(states))
print(json.dumps(out))
"""
            data = [X.tolist() + list(invalid), len(model["channels"])]
            proc = subprocess.run([sys.executable, "-B", "-c", program, str(Path(tool).resolve().parent)],
                                  input=json.dumps(data), text=True, stdout=subprocess.PIPE,
                                  cwd=tmp, check=True)
            self.assertEqual(json.loads(proc.stdout), predict(model, X).tolist() + [None]*len(invalid))

    def test_checked_input_prefix_and_tail(self):
        for n in (1, 4, 6, 7, 8, 9, 33, 96, 97):
            names = [f'G{i+1}' for i in range(n)]
            model = dict(inputs=names, channels=['S1'], rules=[['pos', names[-1]]])
            bad = [[value if i == j else 0. for i in range(n)]
                   for value in (np.nan, np.inf, -np.inf) for j in range(n)]
            extremes = np.array([np.full(n, x) for x in (-0., 0., 1., np.finfo(float).max)])
            source = _kernel(model)[0]
            self.check_native(source, model, extremes, bad)
            if 8 <= n <= 96:
                self.assertIn('_mm_cmpnle_pd', source)
                scalar = '#define PORTSWITCH_SCALAR_CHECK\n' + source
                self.check_native(scalar, model, extremes, bad)

    def test_selector_order_and_checked_state(self):
        m = example(["where", ["pos", "a"], 1., ["where", ["neg", "a"], "b", 0.]])
        source, _ = _kernel(m, coded=True, wide=True)
        self.assertIn(" < 0) return 1", source)
        self.check_native(source, m, np.array([[-1., 2.], [-1., 1.], [0., 7.], [1., 8.]]),
                          [[-1., 3.], [-1., 1.5], [-1., -3.]])
        m = example(["pos", ["abs", ["sub", "a", "b"]]])
        tiny = np.nextafter(0., 1.)
        self.check_native(_kernel(m, wide=True)[0], m,
                          np.array([[0., -0.], [0., tiny], [1.e308, -1.e308]]))

    def test_all_wide_table_rows(self):
        names = list('abcdef')
        weights = [1., 3., 9., 27., 81., 243.]
        pairs = [["mul", selector(k), w] for k, w in zip(names, weights)]
        total = 1.
        for i in [0, 3, 1, 4, 2, 5]:
            total = ["add", total, pairs[i]]
        m = dict(inputs=names, channels=["S1", "S2"],
                 rules=[["gt", ["inv", total], .005], ["gt", total, 256.]])
        src, stats = _kernel(m, wide=True)
        self.assertEqual(stats['coefficients'], 1458)
        self.check_native(src, m, np.array(list(product([0., 1., 2.], repeat=6))))
        # A single zero in the Cartesian product forbids folding the inverse.
        bad = ["sub", total, 1.]
        m['rules'][0] = ["pos", ["inv", bad]]
        src, _ = _kernel(m, wide=True)
        self.assertIn('!isfinite', src)
        self.check_native(src, m, np.ones((1, 6)), [[0.]*6])


    def test_thresholds_and_signed_tables(self):
        levels = [v for t in (.5, 1.5) for v in (np.nextafter(t, 0.), t, np.nextafter(t, 2.))]
        X = np.array(list(product(levels, repeat=2)))
        a, b = selector("a"), selector("b")
        pair = ["add", ["mul", a, 3.], b]
        model = example(a, b, ["signbit", a], ["signbit", selector("a", -0.)],
                        *[["gt", pair, k+.5] for k in range(8)])
        self.check_native(_kernel(model)[0], model, X, [[np.nan, 0.], [0., np.inf]])

    def test_invalid_inverse_even_in_inactive_branch(self):
        model = example(["and", "b", ["gt", ["inv", selector("a")], .7]], "b")
        X = np.array([[1., 1.], [2., 0.], [2., 1.]])
        self.check_native(_kernel(model)[0], model, X, [[0., 0.], [0., 1.], [1., 3.]])

    def test_signed_zero_in_repeated_section(self):
        model = signed_repeat()
        X = np.array([[1., -0., 0.], [1., 0., -0.], [1., -0., -0.], [1., 0., 0.]])
        np.testing.assert_array_equal(predict(model, X).ravel(), [0, 1, 1, 0])
        for candidate in (model, simplify(model)):
            self.check_native(_kernel(candidate)[0], model, X)

    def test_vsc_fixed_point_and_varying_states(self):
        model, X = vsc()
        reduced = simplify(model)
        for options in ({}, dict(fixed=False, lazy=False)):
            self.check_native(_kernel(reduced, **options)[0], model, X)


if __name__ == "__main__":
    unittest.main()
