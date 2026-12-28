"""Diagnose where a frozen guarded observer can respond to measurement errors.

python -m examples.port_displacement model.json development.npz margins.csv

Fractions scale the difference between recorded and rounded measurements.
This does not change the simulation step or generate new independent data.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from examples.compare_fits import fields, quant
from portswitch_sr.mirror import reversal
from portswitch_sr.physics import Trace
from portswitch_sr.port_balance import observe
from portswitch_sr.port_law import _fields, _memory, _resize, _reverse, step
from portswitch_sr.port_resolution import uncertainty


def displacements(x, names):
    """Vary one measurement family or both, preserving all history columns."""
    subsets = fields(names)
    for fmt, name in [('binary16', 'fp16'), ('sig4', 'sig4')]:
        rounded = np.array(x, dtype=float, copy=True)
        for j in subsets['both']:
            rounded[:, j] = quant(x[:, j], fmt)
        for group in ('current', 'voltage', 'both'):
            cols = subsets[group]
            raw, last = x[:, cols], rounded[:, cols]
            for denominator in (16, 8, 4, 2, 1):
                values = np.array(x, dtype=float, copy=True)
                values[:, cols] = (last if denominator == 1
                                   else raw+(last-raw)/denominator)
                if not np.isfinite(values).all():
                    raise ValueError('Non-finite displacement')
                yield f'{name}_{group}_{denominator}', values


def _readings(model, x, flip, law):
    rails, voltage, current, vf, gate, last = _fields(x, model['names'], len(flip))
    i, u, radius, _, v, ri = observe(model, x, rails, voltage, current, flip,
                                    resolve_inputs=(vf, last))
    raw, g = _memory(i, u, law, model['scale'], model['signal'], last, radius, True, model['resolution'])
    margin, eligible, edge = _reverse(v, vf, gate, last)
    z = i-law[0]*u-np.r_[raw[0], raw[:-1]]
    base = eligible & edge & (g == 0) & np.r_[False, g[:-1] == 0]
    small = base & (abs(z) <= .001*model['signal'])
    valid = small & (margin > radius)
    bound = uncertainty(ri, radius, law, model['resolution'])
    applied = valid & (abs(z) > bound) & (model['edge']['gain'] != 0.)
    return i, z, small, valid, bound, applied, margin, radius


def margins(model, trace):
    """Summarize both orientations of each complete trajectory, without labels."""
    if (trace.time is None or trace.names != model['names'] or trace.channels != model['channels']
            or 'resolution' not in model or model['edge']['method'] != 'guard'):
        raise ValueError('Expected matched time-stamped trajectories and a guarded model')
    idx, sign, flip = reversal(trace.names, trace.channels, model['symmetries'])
    for group in np.unique(trace.group):
        mask = trace.group == group
        x = trace.X[mask]
        dt = step(trace.time[mask])
        law = _resize(np.array(model['law']), dt/model['step'])
        clean, ref, _, ok, *_ = _readings(model, x, flip, law)
        for fmt, inputs in displacements(x, trace.names):
            values = _readings(model, inputs, flip, law)
            mirror = _readings(model, inputs[:, idx]*sign, flip, law)
            for j, (left, right) in enumerate(zip(values, mirror)):
                if not np.array_equal(left, -right if j < 2 else right):
                    raise ValueError(f'Mirror mismatch in measurement {j} for {fmt}')
            i, z, small, valid, bound, applied, margin, radius = values
            overlap = valid & ok
            yield dict(group=int(group), precision=fmt, step_us=round(dt*1e6, 6),
                       rows=len(inputs), residual_ok=int(small.sum()),
                       radius_ok=int(valid.sum()), applied=int(applied.sum()),
                       overlap=int(overlap.sum()),
                       covered=int((overlap & (abs(z-ref) <= bound)).sum()),
                       current_rmse=float(np.sqrt(np.mean((i-clean)**2))),
                       median_margin=float(np.median(margin[small])) if small.any() else '',
                       median_radius=float(np.median(radius[small])) if small.any() else '',
                       mirror_differences=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'trace', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raw = args.model.read_bytes()
    rows = list(margins(json.loads(raw), Trace.read(args.trace)))
    metadata = dict(model_sha256=hashlib.sha256(raw).hexdigest(),
                    data_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest())
    with args.output.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], *metadata])
        writer.writeheader()
        writer.writerows(dict(**row, **metadata) for row in rows)


if __name__ == '__main__':
    main()
