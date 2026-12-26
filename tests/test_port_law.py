import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from portswitch_sr.mirror import mirror
from portswitch_sr.physics import Trace
from portswitch_sr.port_law import (_memory, _partition, _resize, _switch_loss,
                                    predict, search, step)
from portswitch_sr.port_law_c import export


def fixture():
    """Independent two-branch circuit with a first-order external load."""
    v, i, state, current = [], [], [], []
    t = np.arange(161)
    rails = np.column_stack([1+.05*np.sin(t), 1+.04*np.cos(t)])
    gates = np.tile([[1, 0], [1, 0], [0, 0], [0, 1], [0, 1], [0, 0]], (27, 1))[:len(t)]
    previous = 0.
    for (P, N), (g1, g2) in zip(rails, gates):
        for a in ([1.] if g1 else [.001, 1.]):
            for b in ([1.] if g2 else [.001, 1.]):
                u = (a*P-b*N-.8*previous)/(a+b+.1)
                x, y = P-u, N+u
                if ((a == 1.) == bool(g1 or x < 0) and (b == 1.) == bool(g2 or y < 0)):
                    v.append([x, y])
                    i.append([a*x, b*y])
                    state.append([1 if x < 0 else 2*g1, 1 if y < 0 else 2*g2])
                    current.append(a*x-b*y)
        previous = current[-1]
    names = ('G1 G2 G1_prev G2_prev Udcp1_prev Udcn1_prev vce1_prev vce2_prev '
             'ice1_prev ice2_prev io_prev s1_prev s2_prev vfvd').split()
    data = np.column_stack((gates[1:], gates[:-1], rails[:-1], v[:-1], i[:-1],
                            current[:-1], state[:-1], np.zeros(len(t)-1)))
    sym = [dict(channels=[2, 1], reverse=['io'], ports=dict(Udcp1='Udcn1', Udcn1='Udcp1'))]
    return Trace(data, names, np.array(state[1:]), ['S1', 'S2'], np.zeros(len(data)), t[1:]*1e-5), sym


class PortLaw(unittest.TestCase):
    def test_homogeneous_margin(self):
        # A change of scale moves the raw margin across the boundary, but not m/|I-h|.
        t = np.arange(160)
        edge = (t >= 40).astype(float)
        i = np.where(t % 2, -1., 1.) * (1. + (t % 17))
        v = i * .2
        h = i * .75
        low = (t % 3 == 0)
        margin = np.abs(i-h) * np.where(low, .25, 1.)
        slope = np.where(edge == 0, .05, np.where(low, .125, -.25))
        law = np.array([.25, .75, 0., 0., 0.])
        rows = np.column_stack([margin, edge, i, .25*v + h + slope*i, v,
                                i, v, i, v])
        flipped = rows.copy()
        flipped[:, 2:] *= -1
        paired = [rows, flipped]
        corr = _partition(paired, law, 'memory')
        self.assertAlmostEqual(corr['cut'], .625)
        self.assertAlmostEqual(corr['low'], .125)
        self.assertAlmostEqual(corr['high'], -.25)
        self.assertAlmostEqual(corr['held'], .05)
        self.assertLess(_switch_loss(paired, law, corr), 1e-22)
        self.assertGreater(_switch_loss(paired, law, _partition(paired, law, 'voltage')), 1.)
        self.assertIsNone(_partition(paired, np.array([.25, 1., 0., 0., 0.]), 'memory'))
        self.assertIsNone(_partition([rows[:10]], law, 'current'))
        with self.assertRaises(ValueError):
            _partition(paired, law, 'unknown')

    def test_opt_in_margin(self):
        data, spec = fixture()
        original = search(data, spec)
        self.assertEqual(original['schema'], 'port-law-v2')
        self.assertNotIn('mode', original['selection'])
        trial = search(data, spec, relative=True)
        self.assertIn('mode', trial['selection'])
        np.testing.assert_array_equal(predict(trial, data.X, trial['step']), data.y)
        corr = dict(basis='memory', cut=.5, low=.1, high=-.1, held=0.)
        wrong = dict(original, correction=corr)
        with self.assertRaises(ValueError):
            export(wrong)
        with self.assertRaises(ValueError):
            predict(wrong, data.X, trial['step'])
        current = dict(wrong, schema='port-law-v3')
        self.assertIn('ps_corr[1]*fabs(i-h)', export(current))
        self.assertNotIn('@LIMIT@', export(current))
        with self.assertRaises(ValueError):
            export(dict(current, correction=dict(corr, basis='missing')))
        for dt in (1e-5, 5e-6):
            y = predict(current, data.X, dt)
            np.testing.assert_array_equal(y, predict(current, mirror(data, spec).X, dt)[:, ::-1])

    def test_step_and_dc(self):
        self.assertEqual(step([0., 1e-5, 2e-5]), 1e-5)
        for times in (None, [1], [1, 1], [0, 1, 3]):
            with self.assertRaises(ValueError):
                step(times)
        w = np.array([.01, .8, .005, 0., 0.])
        b, a, c, d, e = _resize(w, .5)
        self.assertAlmostEqual((b+c+e)/(1-a-d), .015/.2)
        self.assertAlmostEqual(a*a, .8)

    def test_history(self):
        u = np.array([1., .8, .6, .01, .008, .007])
        i = np.array([.1, .11, .12, .13, .1, .09])
        last = np.zeros((6, 2))
        law = np.array([.1, .4, 0., 0., 0.])
        h, g = _memory(i, u, law, 1., 1., last)
        self.assertGreater(g[3], 0)
        for n in range(1, len(i)+1):
            a, b = _memory(-i[:n], -u[:n], law, 1., 1., last[:n])
            np.testing.assert_allclose(a, -h[:n])
            np.testing.assert_array_equal(b, g[:n])

    def test_paired_fit(self):
        data, spec = fixture()
        model = json.loads(json.dumps(search(data, spec)))
        self.assertEqual(model['paired_rows'], len(data.X)*2)
        p = predict(model, data.X, 1e-5)
        np.testing.assert_array_equal(p, data.y)
        flipped = mirror(data, spec)
        for dt in [1e-5, 5e-6]:
            z = predict(model, data.X, dt)
            np.testing.assert_array_equal(z, predict(model, flipped.X, dt)[:, ::-1])
            h = data.X.copy()
            h[:, -3:-1] = 0.
            np.testing.assert_array_equal(z, predict(model, h, dt))
            np.testing.assert_array_equal(z[:31], predict(model, h[:31], dt))
        with self.assertRaises(ValueError):
            predict(model, data.X, 0)
        with self.assertRaises(ValueError):
            predict(model, data.X[::2], 1e-5)

    def test_port_export(self):
        data, spec = fixture()
        model = search(data, spec)
        source = export(model)
        self.assertEqual(source, export(json.loads(json.dumps(model))))
        self.assertIn('int ps_step(', source)
        self.assertNotIn('malloc(', source)
        with self.assertRaises(ValueError):
            export(dict(model, signal=float("inf")))
        with self.assertRaises(ValueError):
            export(dict(model, network=dict(model['network'], path=[-1])))

    @unittest.skipUnless(shutil.which('gcc'), "GCC required for C99 streaming checks")
    def test_streaming(self):
        data, spec = fixture()
        model = search(data, spec)
        # Use a single compiled executable at both intervals and in both directions.
        harness = r"""
#include <stdio.h>
int main(int argc, char **argv) {
    double row[PS_INPUTS];
    signed char states[PS_N];
    ps_context ctx = {0};
    if (argc != 2 || ps_init(&ctx,0.) != -1) return 2;
    if (ps_init(&ctx,argv[1][0]=='1' ? 1e-5 : 5e-6)) return 3;
    int first=1;
    FILE *inputs=fopen("rows.bin","rb");
    if (!inputs) return 6;
    while (fread(row,sizeof(double),PS_INPUTS,inputs)==PS_INPUTS) {
        if (!first) {
            int i=ps_last[0];
            row[i]=1.-row[i];
            if (ps_step(&ctx,row,states) != -2) return 4;
            row[i]=1.-row[i];
        }
        first=0;
        if (ps_step(&ctx,row,states)) return 5;
        for (int j=0;j<PS_N;j++) printf("%d ", (int)states[j]);
    }
    fclose(inputs);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'cell.c').write_text(export(model)+harness, encoding='ascii')
            subprocess.run(['gcc', '-O2', '-std=c99', '-ffp-contract=off',
                            'cell.c', '-lm', '-o', 'cell.exe'], cwd=folder, check=True)
            for dt, flag in [(1e-5, '1'), (5e-6, '2')]:
                for d in [data, mirror(data, spec)]:
                    (folder/'rows.bin').write_bytes(d.X.tobytes())
                    res = subprocess.run([str(folder/'cell.exe'), flag], cwd=folder,
                                         stdout=subprocess.PIPE, check=True)
                    states = np.fromstring(res.stdout.decode('ascii'), dtype=int, sep=' ')
                    np.testing.assert_array_equal(states.reshape(d.y.shape), predict(model, d.X, dt))
