"""Generate the conditional C kernel with public inputs and synthetic rows."""
from copy import deepcopy
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from examples.conditional_review import _layout, capture, main, profile, source
from examples.phase_review import _stages
from portswitch_sr.compact import _kernel
from portswitch_sr.simplify import simplify


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "desktop/models17/VSC.json"
CAL = ROOT / "desktop/vsc_calibration.json"


class ConditionalReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(MODEL.read_bytes())
        cls.cal = json.loads(CAL.read_bytes())

    def test_profile_matches_public_data(self):
        d = _layout(self.model, self.cal)
        self.assertEqual(d.gates, list(range(6)))
        self.assertEqual(sorted(d.el), list(range(18, 66)))
        self.assertEqual(d.slots, list(range(12, 18)))
        text = profile(d)
        self.assertIn("where_slot[2][16]", text)
        self.assertIn("state_slot[6]={12,15,14,17,16,13}", text)
        self.assertIn("drop_slot=66", text)
        for bad in (0., np.inf, np.nan):
            d.g[0] = bad
            with self.assertRaises(ValueError):
                profile(d)

    def test_reject_layout_variants(self):
        for i, j in ((0, 1), (5, 6), (6, 7), (11, 12), (12, 17), (17, 18), (65, 66)):
            names = self.model["inputs"].copy()
            names[i], names[j] = names[j], names[i]
            with self.subTest(i=i, j=j), self.assertRaises(ValueError):
                source(dict(self.model, inputs=names), self.cal)
        for count in (3, 4., 5, True):
            with self.assertRaises(ValueError):
                source(dict(self.model, stages=count), self.cal)
        with self.assertRaises(ValueError):
            source(dict(self.model, state_codes=dict(off=0, diode=2, igbt=1)), self.cal)

    def test_reject_inconsistent_calibration(self):
        bad = deepcopy(self.cal)
        bad["G"][1] *= 1.1
        with self.assertRaises(ValueError):
            source(self.model, bad)
        for field in ("N", "G", "frequency"):
            bad = self.cal.copy()
            del bad[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                source(self.model, bad)

    def test_instrumentation_fails_closed(self):
        d = _layout(self.model, self.cal)
        base = _kernel(simplify(self.model))[0]
        self.assertEqual(capture(base, d).count("pending |="), 6)
        for before, after in (("int step(", "int predict("), ("} else {", "}else{"),
                              ("s[5] = (int)", "s[4] = (int)"), ("const int b", "int b")):
            with self.subTest(before=before), self.assertRaises(ValueError):
                capture(base.replace(before, after), d)

    def test_exclusive_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "new.c"
            args = [str(MODEL), str(CAL), str(output)]
            main(args)
            src = output.read_text(encoding="ascii")
            self.assertEqual(src.count("int run_packed("), 1)
            self.assertNotIn("run_capture", src)
            self.assertNotIn("benchmark(", src)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(output.read_text(encoding="ascii"), src)

    @unittest.skipUnless(shutil.which("gcc") and platform.machine().lower() in
                         ("amd64", "x86_64", "x86", "i386", "i686"), "requires x86 GCC")
    def test_packed_native(self):
        cc = shutil.which("gcc")
        relative = os.name == "nt" and not cc.isascii()
        with tempfile.TemporaryDirectory(dir=ROOT / "examples/conditional" if relative else None) as tmp:
            folder = Path(tmp)
            cmd = [sys.executable, "-B", "-m", "examples.conditional_review",
                   str(MODEL), str(CAL), str(folder / "new.c")]
            subprocess.run(cmd, cwd=ROOT, check=True)
            (folder / "verify.c").write_text(NATIVE, encoding="ascii")
            flags = []
            if relative:
                base = Path(cc).resolve().parents[1]
                libdirs = [*base.glob("lib/gcc/*/*"), *base.glob("*-w64-mingw32/lib"), base / "lib"]
                flags = ["-B" + Path(os.path.relpath(p, tmp)).as_posix() + "/" for p in libdirs]
                flags.append("-save-temps=obj")
            exe = "check.exe" if os.name == "nt" else "check"
            subprocess.run([cc, *flags, "-std=c99", "-O2", "-ffp-contract=off", "-mf16c",
                            "-mavx", "-Wall", "-Wextra", "-Werror", "verify.c", "-o", exe,
                            "-lm"], cwd=folder, check=True)
            from numpy.lib import NumpyVersion
            if NumpyVersion(np.__version__) >= "2.0.0":
                from numpy._core._multiarray_umath import __cpu_features__ as features
            else:
                from numpy.core._multiarray_umath import __cpu_features__ as features
            if not all(features.get(k) for k in ("AVX", "F16C")):
                self.skipTest("Compiled example requires AVX and F16C for native execution")

            n = 4096
            rng = np.random.default_rng(21)
            x = np.zeros((n, 67))
            x[:, :12] = rng.integers(0, 2, size=(n, 12))
            x[:, 12:18] = rng.integers(0, 3, size=(n, 6))
            x[:, 18:66] = (rng.normal(size=(n, 48)) * 1.e-4).astype(np.float16)
            x[:, 66] = 1.e-4
            # One feasible all-off bridge. The line currents sum to zero.
            # Compute the redundant fields in actual pair order before packing.
            d = _layout(self.model, self.cal)
            x[0, 12:18] = 0.
            x[0, 66] = 0.
            lines = np.ldexp([2., 1., -3.], -21)
            volts = .5 + np.column_stack([lines, -lines]).ravel() / (2 * d.g[0])
            for line, current, voltage, bus in d.blocks:
                x[0, bus] = 1.
                x[0, line] = lines
                x[0, current] = (d.g[0] * volts).astype(np.float16)
                x[0, voltage] = volts.astype(np.float16)
            x[:, 18:66].astype(np.float16).tofile(folder / "histories")
            x[:, [*range(18), 66]].tofile(folder / "gates_states_drop.bin")
            subprocess.run([str(folder / exe)], cwd=folder, check=True)
            actual = np.fromfile(folder / "states", np.int8).reshape(5, n, 6)
            logs = np.fromfile(folder / "masks", np.uint8).reshape(5, n, 3)
            a, b, c, d = _stages(self.model)(x).transpose(1, 0, 2)
            np.testing.assert_array_equal(actual[0], d)
            two = (a == c) & (a > 0) & (b == 0) & (d == 0)
            three = (a != c) & (c > 0) & (a > 0) & (b == 0) & (d == a)
            self.assertTrue(two.any() and three.any())
            for kind in range(5):
                active = (logs[kind, :, :, None] >> np.arange(6)) & 1
                np.testing.assert_array_equal(active[:, 0], two & (kind != 0))
                np.testing.assert_array_equal(active[:, 1], three & (kind in (2, 3)))
                changed = actual[kind] != d
                np.testing.assert_array_equal(active[:, 2], changed)
                self.assertFalse((changed & (actual[kind] == 0)).any())
                self.assertFalse((changed & ~(two | three)).any())


NATIVE = r"""
#include "new.c"
#include <stdio.h>
#define REQUIRE(check) do { if (!(check)) return __LINE__; } while (0)
enum { nrows=4096 };
static uint16_t h[nrows*48];
static double v[nrows*19];
static signed char y[nrows*6];
static review_log logs[nrows];

int main(void) {
    FILE *f=fopen("histories","rb");
    REQUIRE(f && fread(h,sizeof(*h),nrows*48,f)==nrows*48);
    fclose(f);
    f=fopen("gates_states_drop.bin","rb");
    REQUIRE(f && fread(v,sizeof(*v),nrows*19,f)==nrows*19);
    fclose(f);
    FILE *states=fopen("states","wb"), *masks=fopen("masks","wb");
    REQUIRE(states && masks);
    double lo,hi;
    REQUIRE(interval(-0.,&lo,&hi) && signbit(hi) && lo==-0x1p-25);
    REQUIRE(interval(0.,&lo,&hi) && !signbit(lo) && hi==0x1p-25);
    double x[67],cell[67],line[67];
    unpack_row(x,h,v);
    REQUIRE(derive(x,cell,line,NULL));
    for (int lag=0;lag<2;lag++) {
        const int *loc=where_slot[lag];
        REQUIRE(fabs(cell[loc[1]]+cell[loc[2]]+cell[loc[3]])<1.e-17);
        for (int j=0;j<16;j++) {
            REQUIRE(interval(x[loc[j]],&lo,&hi));
            REQUIRE(cell[loc[j]]>lo && cell[loc[j]]<hi);
            REQUIRE(isfinite(line[loc[j]]));
        }
    }
    x[state_slot[0]]=1.;
    REQUIRE(!derive(x,cell,line,NULL));
    REQUIRE(run_packed(NULL,v,y,1,0,0,NULL)==-1);
    REQUIRE(run_packed(h,NULL,y,1,0,0,NULL)==-1);
    REQUIRE(run_packed(h,v,NULL,1,0,0,NULL)==-1);
    REQUIRE(run_packed(h,v,y,0,0,0,NULL)==-1);
    REQUIRE(run_packed(h,v,y,1,0,5,NULL)==-1);
    REQUIRE(run_packed(h,v,y,1,-1,0,NULL)==-1);
    REQUIRE(run_packed(h,v,y,1,2,0,NULL)==-1);
    for (int kind=0;kind<5;kind++) {
        REQUIRE(run_packed(h,v,y,nrows,0,kind,logs)==0);
        REQUIRE(fwrite(y,1,sizeof(y),states)==sizeof(y));
        for (int i=0;i<nrows;i++) {
            fputc(logs[i].gate2,masks);
            fputc(logs[i].gate3,masks);
            fputc(logs[i].accepted,masks);
        }
        REQUIRE(run_packed(h,v,y,64,1,kind,NULL)==0);
        signed char prev[6]={0};
        for (int r=0;r<64;r++) {
            double a[19];
            memcpy(a,v+19*r,sizeof(a));
            if (r) for(int j=0;j<6;j++) a[12+j]=prev[j];
            REQUIRE(run_packed(h+48*r,a,prev,1,0,kind,NULL)==0);
            REQUIRE(!memcmp(y+6*r,prev,sizeof(prev)));
        }
        for (int i=0;i<19;i++) {
            double old=v[19+i];
            v[19+i]=i<12?.5:(i<18?3.:-1.);
            REQUIRE(run_packed(h,v,y,2,1,kind,NULL)==2);
            v[19+i]=NAN;
            REQUIRE(run_packed(h,v,y,2,0,kind,NULL)==2);
            v[19+i]=old;
        }
        for (int i=0;i<48;i++) {
            uint16_t old=h[48+i];
            h[48+i]=(i%2)?0x7e00:0xfc00;
            REQUIRE(run_packed(h,v,y,2,0,kind,NULL)==2);
            h[48+i]=old;
        }
    }
    fclose(states);
    fclose(masks);
    return 0;
}
"""
