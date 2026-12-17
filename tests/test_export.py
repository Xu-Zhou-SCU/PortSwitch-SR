"""Cross-language checks. Native cases run if the respective compiler is on PATH."""
import csv
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from portswitch_sr.export import export
from portswitch_sr.physics import predict


POSITIVE = ["pos", ["sub", "vce1_prev", 1e-6]]
REVERSED = ["neg", ["mul", "ice1_prev", -1.25]]
MODEL = {
    "inputs": ["G1", "vce1_prev", "ice1_prev"],
    "channels": ["S1", "S2", "S3", "S4"],
    "rules": [
        ["mul", 2, ["and", "G1", POSITIVE]],
        ("add", POSITIVE, ["or", REVERSED, ["not", "G1"]]),
        ["gt", ["abs", "ice1_prev"], 0.5],
        ["add", 0, ["signbit", "ice1_prev"]],
    ],
}
SAMPLES = np.array([[0., 0., 0.], [0., -0., -0.], [.5, 1e-6, -.5], [1., -1., .5],
                    [.50000001, 1.0001e-6, 1.], [1., 2., -1.]])
TABLE = np.arange(1., 13.).reshape(4, 3)


class TestExport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        export(MODEL, self.folder)

    def test_python_and_symbolic(self):
        api = runpy.run_path(str(self.folder / "model.py"))
        for x, expected in zip(SAMPLES, predict(MODEL, SAMPLES)):
            result = api["step"](x)
            self.assertEqual(result, expected.tolist())
            self.assertEqual(api["resistance"](result, TABLE), TABLE[np.arange(4), expected].tolist())
        for x in ([1., 2.], [1., 2., float("nan")]):
            with self.assertRaises(ValueError):
                api["step"](x)
        with self.assertRaises(ValueError):
            api["resistance"]([0, 1, 2, -1], TABLE)
        with (self.folder / "rules.csv").open(newline="", encoding="ascii") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["expression"] for r in rows if r["kind"] == "input"], MODEL["inputs"])
        self.assertEqual([r["symbol"] for r in rows if r["kind"] == "output"], MODEL["channels"])
        self.assertEqual(sum(r["expression"].startswith("pos(") for r in rows), 1)
        tex = (self.folder / "rules.tex").read_text(encoding="ascii")
        self.assertIn(r"vce1\_prev", tex)
        self.assertIn(r"\times 10^{-06}", tex)
        self.assertLessEqual(max(map(len, (self.folder / "model.f90").read_text().splitlines())), 132)

    def test_reject_malformed_expressions(self):
        for expr in ("unknown", ["unknown", 1], ["add", 1], [], float("inf"), None, ["abs", 0, 0]):
            with self.assertRaises(ValueError):
                export(dict(MODEL, rules=[expr] * 4), self.folder / "bad")
        with self.assertRaises(ValueError):
            export(dict(MODEL, inputs=["G1", "ice1_prev", "vce1_prev\nx"]), self.folder / "bad")
        self.assertFalse((self.folder / "bad").exists())
        with self.assertRaises(FileExistsError):
            export(MODEL, self.folder)

    def _native(self, compiler, source, flags):
        tool = shutil.which(compiler)
        if tool is None:
            self.skipTest(f"{compiler} unavailable")
        library = self.folder / "kernel.so"
        subprocess.run([tool, *flags, "-shared", "-fPIC", "-O2", source, "-o", str(library)],
                       cwd=self.folder, check=True)
        # A child process releases the shared library before Windows removes the directory.
        program = """
import ctypes as ct
import json
import os
import sys

if os.name == 'nt':
    dll_dir = os.add_dll_directory(sys.argv[2])
lib = ct.CDLL(sys.argv[1])
real, state = ct.c_double, ct.c_int
lib.step.argtypes = [ct.POINTER(real), ct.POINTER(state)]
lib.resistance.argtypes = [ct.POINTER(state), ct.POINTER(real), ct.POINTER(real)]
rows, table = json.load(sys.stdin)
results = []
for x in rows:
    s, r = (state*4)(), (real*4)()
    if lib.step((real*3)(*x), s) or lib.resistance(s, (real*12)(*table), r):
        raise ValueError("Native kernel failed")
    results.append([list(s), list(r)])
if lib.step((real*3)(0, 0, float('nan')), s) == 0:
    raise ValueError("Accepted nonfinite input")
if lib.resistance((state*4)(1, 0, -1, 2), (real*12)(*table), r) == 0:
    raise ValueError("Accepted invalid state")
print(json.dumps(results))
"""
        proc = subprocess.run([sys.executable, "-c", program, str(library), str(Path(tool).resolve().parent)],
                              text=True,
                              input=json.dumps([SAMPLES.tolist(), TABLE.ravel().tolist()]),
                              stdout=subprocess.PIPE, check=True)
        expected = [[y.tolist(), TABLE[np.arange(4), y].tolist()] for y in predict(MODEL, SAMPLES)]
        self.assertEqual(json.loads(proc.stdout), expected)

    def test_c(self):
        self._native("gcc", "model.c", ["-std=c99"])

    def test_cpp(self):
        self._native("g++", "model.c", ["-x", "c++", "-std=c++11"])

    def test_fortran(self):
        self._native("gfortran", "model.f90", ["-std=f2008"])
