"""Check recurrence extraction using only a public model and synthetic rows."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from portswitch_sr.compact import _kernel
from portswitch_sr.loop_kernel import _certify, _emit, loop_kernel
from portswitch_sr.simplify import simplify


class LoopKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "desktop/models17/VSC.json"
        cls.full = json.loads(path.read_bytes())
        cls.model = simplify(cls.full)

    def test_preserves_graph_and_interface(self):
        original = deepcopy(self.model)
        src, proof = loop_kernel(self.model)
        self.assertEqual(original, self.model)
        base, _ = _kernel(self.model)
        self.assertLess(len(src), len(base))
        self.assertEqual(proof["solves"], 4)
        self.assertEqual(proof["operators"]-proof["template_operators"], proof["covered"])
        self.assertEqual(proof["checked_aliases"], 12)
        self.assertEqual(proof["loop_source"], len(src))
        self.assertEqual(len(proof["substitutions"]), 3)
        self.assertIn("trial_i == 3 ||", src)
        self.assertNotIn("psv_visits", src)
        for a, b in proof["pairs"]:
            self.assertIn(f"(v{a} == v{b})", src)
            self.assertIn(f"(signbit(v{a}) == signbit(v{b}))", src)
            self.assertIn(f"v{a} = v{b};", src)
        self.assertEqual(src[src.index("int resistance("):], base[base.index("int resistance("):])
        self.assertIn("if (!x || !s) return 1;", src)
        self.assertEqual(src.count("if (_mm_movemask_pd("), base.count("if (_mm_movemask_pd("))

    def test_unsupported_graphs(self):
        aliases = deepcopy(self.model)
        aliases["rules"][0] = aliases["rules"][1]
        for item in [None, {}, {"stages": 4}, aliases, dict(self.model, rules=[]),
                     dict(self.model, inputs=["bad-name"]),
                     dict(inputs=["x"], channels=["a"], rules=["x"], stages=4),
                     *(dict(self.model, stages=t) for t in (True, 3, 4., 5))]:
            with self.assertRaises(ValueError):
                loop_kernel(item)

    def test_modified_recurrent_inverse(self):
        # Change one later solve only. Neither a new checked inverse nor
        # an arithmetically similar expression may silently replace it.
        inv = [i for i, (_, e) in enumerate(self.full["bindings"]) if e[0] == "inv"]
        for i in (inv[-1], inv[-5], inv[-9]):
            for op in ("abs", "inv"):
                graph = deepcopy(self.full)
                e = graph["bindings"][i][1]
                e[:] = [op, ["add", e[1], -0.0]]
                with self.assertRaises(ValueError):
                    loop_kernel(graph)

    def test_reject_unrecognized_exporter(self):
        src = _kernel(self.model)[0]
        cert = _certify(self.model)
        for old, new in [("} else {", "}else{"), ("double pass", "float pass"),
                         (" == v", " != v"), (" = v", " = -v")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                _emit(src.replace(old, new), cert)

    @unittest.skipUnless(shutil.which("gcc"), "GCC is needed for native ABI checks")
    def test_native_boundary_cases(self):
        seed = np.random.default_rng(28)
        data = seed.normal(size=(384, 67))
        data[:, :12] = seed.integers(2, size=(len(data), 12))
        data[:, 12:18] = seed.integers(3, size=(len(data), 6))
        data[0] = 0.
        data[1] = -0.
        data[2, 12:18] = -0.
        data[3, :6] = -0.
        data[4, 18:] = np.nextafter(0., 1.)
        data[5, 18:] = np.finfo(float).max
        for j in range(67):
            for k, v in enumerate((np.nan, np.inf, -np.inf)):
                data[6+j*3+k, j] = v
        base = _kernel(self.model)[0]
        trial = loop_kernel(self.model)[0]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for stem, src in [("a", base), ("b", trial)]:
                (folder/f"{stem}.c").write_text(src, encoding="ascii")
            check = r"""
#include <stdio.h>
int a(const double *, int *);
int b(const double *, int *);
int main(void) {
    double x[67] = {0};
    int u[6], v[6];
    if (b(NULL, v) != 1 || b(x, NULL) != 1) return 1;
    FILE *f = fopen("rows.bin", "rb");
    if (!f) return 2;
    for (int r = 0; r < 384; ++r) {
        if (fread(x, sizeof(double), 67, f) != 67) return 3;
        int first = a(x, u), second = b(x, v);
        if (first != second || (r >= 6 && r < 207 && !second)) return 4;
        if (!second) for (int j = 0; j < 6; ++j) if (u[j] != v[j]) return 5;
    }
    fclose(f);
    return 0;
}
"""
            data.tofile(folder/"rows.bin")
            (folder/"main.c").write_text(check, encoding="ascii")
            flags = ["gcc", "-save-temps=obj", "-std=c99", "-O2", "-ffp-contract=off"]
            # MinGW binutils can require relative library paths when the
            # Windows toolchain lives under a non-ASCII directory.
            root = Path(shutil.which("gcc")).resolve().parents[1]
            if os.name == "nt" and not str(root).isascii() and root.drive == folder.drive:
                for path in [*root.glob("lib/gcc/*/*"), *root.glob("*-mingw*/lib"), root/"lib"]:
                    if path.is_dir():
                        flags.append("-B" + Path(os.path.relpath(path, folder)).as_posix() + "/")
            for name in ("a", "b"):
                subprocess.run(flags + [f"-Dstep={name}", f"-Dresistance=res_{name}",
                                        "-c", f"{name}.c"], cwd=folder, check=True)
            exe = "run.exe" if os.name == "nt" else "run"
            subprocess.run(flags + ["a.o", "b.o", "main.c", "-lm", "-o", exe],
                           cwd=folder, check=True)
            subprocess.run([str(folder/exe)], cwd=folder, check=True)


if __name__ == "__main__":
    unittest.main()
