"""Audit the causal current history of a frozen, paired port observer.

Run python -m examples.shunt_history model.json development.npz output.csv.
Use --joint for the ten joint measurement displacements. Input groups must
be complete trajectories. No truth labels enter the diagnostic calculations.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from examples.port_displacement import displacements
from portswitch_sr.mirror import reversal
from portswitch_sr.physics import Trace
from portswitch_sr.port_balance import observe
from portswitch_sr.port_law import _fields, _memory, _resize, step


def _history(model, values, flip, law):
    rails, v, i, vf, _, last = _fields(values, model['names'], len(flip))
    i, u, radius, *_ = observe(model, values, rails, v, i, flip,
                              resolve_inputs=(vf, last))
    h, g = _memory(i, u, law, model['scale'], model['signal'], last, radius,
                   model['boundary']['mode'] in ('history', 'joint'),
                   model['resolution'])
    if not all(np.isfinite(x).all() for x in (h, g, radius)):
        raise ValueError('Non-finite observer history')
    return h, g, radius


def _inputs(values, names, joint):
    yield 'nominal', values
    if joint:
        for precision, x in displacements(values, names):
            if '_both_' in precision:
                yield precision, x


def audit(model, trace, joint=False):
    """Report state interruptions, uncertainty and mirror checks in each group."""
    if (trace.time is None or trace.names != model['names']
            or trace.channels != model['channels'] or 'resolution' not in model):
        raise ValueError('Expected a paired measurement model and matching timed trace')
    idx, signs, flip = reversal(trace.names, trace.channels, model['symmetries'])
    for group in np.unique(trace.group):
        mask = trace.group == group
        dt = step(trace.time[mask])
        law = _resize(np.array(model['law']), dt/model['step'])
        threshold = .001*model['signal']
        for precision, x in _inputs(trace.X[mask], trace.names, joint):
            h, g, r = _history(model, x, flip, law)
            hm, gm, rm = _history(model, x[:, idx]*signs, flip, law)
            if not (np.array_equal(h, -hm) and np.array_equal(g, gm)
                    and np.array_equal(r, rm)):
                raise ValueError(f'History reflection failed in {group}, {precision}')
            active = g > 0
            if precision == 'nominal':
                nominal, original = active, h
            prior = np.r_[False, active[:-1]]
            continued = prior & active
            lag = np.r_[0., r[:-1]]
            prev = np.r_[0., g[:-1]]
            improved = continued & (lag > r)
            wide = improved & (prev*lag > threshold)
            span = r + abs(law[1])*lag + abs(law[3])*np.r_[0., lag[:-1]]
            yield dict(group=int(group), precision=precision, step_us=round(dt*1e6, 6),
                       rows=len(x), active=int(active.sum()),
                       starts=int((active & ~prior).sum()),
                       exits=int((~active & prior).sum()),
                       isolated_gaps=int((~active & prior & np.r_[active[1:], False]).sum()),
                       absent_vs_nominal=int((nominal & ~active).sum()),
                       extra_vs_nominal=int((~nominal & active).sum()),
                       updates=int((continued & (g != prev)).sum()),
                       radius_decreases=int(improved.sum()),
                       uncertain_lag_decreases=int(wide.sum()),
                       wide_span=int((continued & (prev*span > threshold)).sum()),
                       max_history_change=float(np.max(abs(h-original))),
                       mirror_history_differences=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'trace', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--joint', action='store_true')
    args = parser.parse_args()
    raw = args.model.read_bytes()
    meta = dict(model_sha256=hashlib.sha256(raw).hexdigest(),
                data_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest())
    records = list(audit(json.loads(raw), Trace.read(args.trace), args.joint))
    if not records:
        raise ValueError('Empty development recording')
    with args.output.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[*records[0], *meta])
        writer.writeheader()
        writer.writerows(dict(**r, **meta) for r in records)


if __name__ == '__main__':
    main()
