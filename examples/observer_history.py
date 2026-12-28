"""Separate instantaneous errors from the effects of an observer's past inputs.

Run python -m examples.observer_history model.json development.npz output.csv.
GCC on PATH is needed to compile the model's own C99 streaming kernel. The
two natural paths advance normally. The other states are disposable copies
for sensitivity analysis, never used for inference, training or selection.
"""
import argparse
import csv
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from examples.port_displacement import displacements
from portswitch_sr.mirror import reversal
from portswitch_sr.physics import Trace
from portswitch_sr.port_law import _fields, predict, step
from portswitch_sr.port_law_c import export


# Bits select the disturbed source for today's input, prior conductance,
# dynamic current history and remaining prior fields, respectively.
_WRAPPER = """
int ps_history(const double *x, const double *z, signed char *out,
               size_t rows, double dt) {
    ps_context a, b;
    if (ps_init(&a,dt) || ps_init(&b,dt)) return -1;
    for (size_t k=0;k<rows;k++) {
        ps_context clean=a, disturbed=b;
        for (int mask=0;mask<16;mask++) {
            ps_context t=(mask&8) ? disturbed : clean;
            t.g=(mask&2) ? disturbed.g : clean.g;
            t.h=(mask&4) ? disturbed.h : clean.h;
            t.older=(mask&4) ? disturbed.older : clean.older;
            if (ps_step(&t,(mask&1)?z:x,out)) return -2;
            if (!mask) a=t;
            if (mask==15) b=t;
            out+=PS_N;
        }
        x+=PS_INPUTS;
        z+=PS_INPUTS;
    }
    return 0;
}
"""


def source(model):
    if model.get('schema') != 'port-law-v7':
        raise ValueError('Expected a frozen paired measurement observer')
    return export(model)+_WRAPPER


def _kernel(model, library):
    dll = ct.CDLL(str(library))
    fn = dll.ps_history
    fn.argtypes = [ct.c_void_p]*3+[ct.c_size_t, ct.c_double]
    fn.restype = ct.c_int
    columns = len(model['names'])
    n = len(model['channels'])

    def call(x, z, dt):
        x, z = (np.ascontiguousarray(v, dtype=np.float64) for v in (x, z))
        if x.ndim != 2 or x.shape != z.shape or x.shape[1] != columns:
            raise ValueError('Incompatible measurement matrices')
        y = np.empty((len(x), 16, n), dtype=np.int8)
        if fn(x.ctypes.data, z.ctypes.data, y.ctypes.data, len(x), dt):
            raise ValueError('Observer failed during replay')
        return y
    call.library = dll
    return call


def _counts(y, truth):
    if y.shape != (len(truth), 16, truth.shape[1]):
        raise ValueError('Expected sixteen predictions per time step')
    error = (y > 0) != (truth[:, None, :] > 0)
    a, b, e, t = (error[:, j] for j in (0, 1, 14, 15))
    new = t & ~a
    past = new & e & ~b
    return dict(nominal=int(a.sum()), sample_only=int(b.sum()),
                history_only=int(e.sum()), disturbed=int(t.sum()),
                fixed=int((a & ~t).sum()), added=int(new.sum()),
                sample_exclusive=int((new & b & ~e).sum()),
                history_exclusive=int(past.sum()),
                either=int((new & b & e).sum()),
                joint=int((new & ~b & ~e).sum()),
                past_g=int((past & error[:, 2]).sum()),
                past_current=int((past & error[:, 4]).sum()),
                past_g_and_current=int((past & error[:, 6]).sum()),
                past_other=int((past & error[:, 8]).sum()))


def audit(model, trace, call):
    """Replay every full group at its actual time step and check both views."""
    if (trace.time is None or not len(trace.X) or trace.names != model['names']
            or trace.channels != model['channels']):
        raise ValueError('Expected a matching timed development recording')
    idx, sign, flip = reversal(trace.names, trace.channels, model['symmetries'])
    for g in np.unique(trace.group):
        mask = trace.group == g
        x, dt = trace.X[mask], step(trace.time[mask])
        _, _, _, _, gate, last = _fields(x, trace.names, len(flip))
        if not np.array_equal(last[1:], gate[:-1]):
            raise ValueError('Gate history must be continuous within each group')
        clean = predict(model, x, dt)
        reflected = x[:, idx]*sign
        for name, z in displacements(x, trace.names):
            if '_both_' not in name:
                continue
            y = call(x, z, dt)
            if not (np.array_equal(y[:, 0], clean)
                    and np.array_equal(y[:, 15], predict(model, z, dt))):
                raise ValueError('Natural path differs from the Python model')
            if not np.array_equal(y, call(reflected, z[:, idx]*sign, dt)[:, :, flip]):
                raise ValueError('Mirrored state paths disagree')
            yield dict(group=int(g), step_us=round(dt*1e6, 6), precision=name,
                       rows=len(x), mirror_diff=0, **_counts(y, trace.y[mask]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.model.read_bytes()
    model = json.loads(raw)
    trace = Trace.read(args.trace)
    code = source(model).encode('ascii')
    meta = dict(model_sha256=hashlib.sha256(raw).hexdigest(),
                data_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(code).hexdigest())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/'audit.c').write_bytes(code)
        name = 'audit.dll' if sys.platform == 'win32' else 'audit.so'
        subprocess.run(['gcc', '-std=c99', '-O2', '-ffp-contract=off', '-fPIC',
                        '-shared', 'audit.c', '-lm', '-o', name], cwd=folder, check=True)
        call = _kernel(model, folder/name)
        try:
            rows = list(audit(model, trace, call))
        finally:
            if sys.platform == 'win32':
                # Windows holds the DLL open until it is explicitly released.
                import _ctypes
                _ctypes.FreeLibrary(call.library._handle)
    with args.output.open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], *meta])
        writer.writeheader()
        writer.writerows(dict(**r, **meta) for r in rows)


if __name__ == '__main__':
    main()
