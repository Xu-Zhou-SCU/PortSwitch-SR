"""Verify terminal-voltage reuse against the compact recurrence."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from examples.terminal_kernel import _emit, _proof, _voltage, main, terminal_kernel
from portswitch_sr.export import _graph
from portswitch_sr.loop_kernel import loop_kernel
from portswitch_sr.simplify import simplify

ROOT = Path(__file__).resolve().parents[1]


class TerminalKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "desktop/models17/VSC.json"
        cls.full = json.loads(cls.path.read_bytes())
        cls.model = simplify(cls.full)

    def test_terminal_proof(self):
        original = deepcopy(self.model)
        src, proof = terminal_kernel(self.model)
        base, prior = loop_kernel(self.model)
        self.assertEqual(original, self.model)
        self.assertEqual({k: proof[k] for k in prior}, prior)
        self.assertEqual(proof["terminal_source"], len(src))
        self.assertLess(len(src), len(base))
        self.assertEqual(proof["original_carries"], len(prior["carry"]))
        self.assertEqual(proof["terminal_carries"], len(self.model["rules"]))
        self.assertLess(proof["terminal_carries"], proof["original_carries"])
        self.assertTrue(proof["removed_terminal_locals"])
        nodes, roots = _graph(self.model)
        self.assertEqual(set(proof["terminal_voltages"]), {_voltage(nodes, k) for k in roots})
        for k, j in proof["terminal_voltages"].items():
            self.assertEqual(proof["substitutions"][2][str(j)], k)
            self.assertIn(f"terminal{k}=v{j};", src)
        for keyword in ("signbit(", "if (!isfinite(", "if (_mm_movemask_pd(", "trial_i == 3"):
            self.assertEqual([s for s in src.splitlines() if keyword in s],
                             [s for s in base.splitlines() if keyword in s])
        self.assertEqual(src[src.index("int resistance("):], base[base.index("int resistance("):])
        self.assertIn("if (!x || !s) return 1;", src)

    def test_unsupported_graphs(self):
        repeated = deepcopy(self.model)
        repeated["rules"][0] = repeated["rules"][1]
        inv = deepcopy(self.full)
        k = max(i for i, (_, e) in enumerate(inv["bindings"]) if e[0] == "inv")
        inv["bindings"][k][1][0] = "abs"
        for item in [None, {}, repeated, inv, dict(self.model, stages=3),
                     dict(self.model, rules=[]),
                     dict(inputs=["x"], channels=["a"], rules=["x"], stages=4)]:
            with self.assertRaises(ValueError):
                terminal_kernel(item)

    def test_damaged_proof_or_emitter(self):
        base, proof = loop_kernel(self.model)
        aliases, allowed = _proof(self.model, proof)
        for old, new in [("double pass", "float pass"), ("break;", "continue;"),
                         ("for (int trial_i", "for (long trial_i")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                _emit(base.replace(old, new), proof, aliases, allowed)
        bad = deepcopy(proof)
        del bad["substitutions"][2][str(next(iter(aliases.values())))]
        with self.assertRaises(ValueError):
            _proof(self.model, bad)
        with self.assertRaises(ValueError):
            _voltage([("literal", "0.0")], 0)

    def test_cli_exclusive_and_invalid(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stderr(io.StringIO()):
            out = Path(temp) / "new.c"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                main([str(self.path), str(out)])
            src, proof = terminal_kernel(self.model)
            self.assertEqual(out.read_bytes(), src.encode("ascii"))
            self.assertEqual(json.loads(stdout.getvalue()), json.loads(json.dumps(proof)))
            out.write_text("untouched", encoding="ascii")
            with self.assertRaises(SystemExit):
                main([str(self.path), str(out)])
            self.assertEqual(out.read_bytes(), b"untouched")
            invalid = Path(temp) / "bad.json"
            missing = Path(temp) / "bad.c"
            for text in ('{"a":1,"a":2}', 'null', '[]', '{', '{"stages":3}'):
                invalid.write_text(text, encoding="ascii")
                with self.assertRaises(SystemExit):
                    main([str(invalid), str(missing)])
                self.assertFalse(missing.exists())

    @unittest.skipUnless(shutil.which("gcc"), "GCC is needed for native ABI checks")
    def test_native_boundary_cases(self):
        seed = np.random.default_rng(29)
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
        base = loop_kernel(self.model)[0]
        trial = terminal_kernel(self.model)[0]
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
