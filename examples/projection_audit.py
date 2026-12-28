"""Compare a frozen port observer to its own unrounded inputs, group by group.

Run python -m examples.projection_audit model.json development.npz output.csv.
The input file contains complete trajectories. No switch labels are used.
This diagnostic neither ranks fits nor estimates independent measurement noise.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from examples.port_pressure import unit_sweep
from portswitch_sr.mirror import reversal
from portswitch_sr.physics import Trace
from portswitch_sr.port_balance import observe
from portswitch_sr.port_law import _fields, step


def _ports(model, x, flip):
    rails, v, i, vf, gates, last = _fields(x, model['names'], len(flip))
    if not np.array_equal(last[1:], gates[:-1]):
        raise ValueError('Supply each continuous gate trajectory as a separate group')
    current, voltage, radius, _, branch_v, _ = observe(
        model, x, rails, v, i, flip, resolve_inputs=(vf, last))
    if not all(np.isfinite(values).all() for values in (current, voltage, radius, branch_v)):
        raise ValueError('Non-finite port reconstruction')
    return current, voltage, radius, branch_v


def _checked(model, x, symmetry):
    idx, signs, flip = symmetry
    i, u, r, v = _ports(model, x, flip)
    mi, mu, mr, mv = _ports(model, x[:, idx]*signs, flip)
    if not (np.array_equal(i, -mi) and np.array_equal(u, -mu)
            and np.array_equal(r, mr) and np.array_equal(v, mv[:, flip])):
        raise ValueError('Port or branch measurements disagree after reflection')
    return i, u, r, v


def _rms(x):
    scale = np.max(np.abs(x), initial=0.)
    return float(scale*np.sqrt(np.mean((x/scale)**2))) if scale else 0.


def audit(model, trace):
    """Measure sensitivity on original clock ticks and on gate transitions."""
    if (trace.time is None or trace.names != model['names']
            or trace.channels != model['channels'] or not len(trace.X)
            or model.get('schema') != 'port-law-v7'):
        raise ValueError('Expected a matching timed recording and measurement observer')
    symmetry = reversal(trace.names, trace.channels, model['symmetries'])
    for group in np.unique(trace.group):
        selected = trace.group == group
        dt = step(trace.time[selected])
        x = trace.X[selected]
        _, _, _, _, gate, last = _fields(x, trace.names, len(trace.channels))
        edge = np.any(gate != last, axis=1)
        i0, u0, _, v0 = _checked(model, x, symmetry)
        for fmt, z in unit_sweep(x, trace.names):
            i, u, radius, v = _checked(model, z, symmetry)
            di, du = i-i0, u-u0
            yield dict(group=int(group), step_us=round(dt*1e6, 6),
                       precision=fmt, rows=len(z), gate_changes=int(edge.sum()),
                       current_rms=_rms(di), voltage_rms=_rms(du),
                       current_edge_rms=_rms(di[edge]) if edge.any() else None,
                       voltage_edge_rms=_rms(du[edge]) if edge.any() else None,
                       branch_voltage_rms=_rms(v-v0),
                       beyond_radius=int((abs(du) > radius).sum()),
                       mirror_differences=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = args.model.read_bytes()
    meta = dict(model_sha256=hashlib.sha256(raw).hexdigest(),
                data_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest())
    records = list(audit(json.loads(raw), Trace.read(args.trace)))
    if not records:
        raise ValueError('Empty trajectory set')
    with args.output.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[*records[0], *meta])
        writer.writeheader()
        writer.writerows(dict(**r, **meta) for r in records)


if __name__ == '__main__':
    main()
