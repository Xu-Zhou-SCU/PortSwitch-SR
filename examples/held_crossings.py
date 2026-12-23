"""Offline port-current diagnostics. Never use the subsequent measurement in fit or step.

    python -m examples.held_crossings trace.npz --eps-i 1e-6

Counts extrapolated crossings per port and complete trajectory, independently
of any device prediction. A port event can affect zero, one or several devices.
"""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from portswitch_sr.audit import _group_rows
from portswitch_sr.physics import Trace


def audit(trace, eps_i):
    """Look ahead only inside one trajectory and only for post hoc scoring."""
    if not math.isfinite(eps_i) or eps_i < 0:
        raise ValueError("Expected a finite nonnegative current tolerance")
    x = dict(zip(trace.names, trace.X.T))
    gates = [k for k in x if re.fullmatch(r'G[1-9]\d*', k)]
    ports = [k for k in x if re.fullmatch(r'io\d*_prev', k)]
    if (not gates or not ports or any(k + '_prev' not in x for k in gates)
            or any(k + '2' not in x for k in ports) or trace.time is None):
        raise ValueError("Supply time, gates at two steps and two lags of every port current")
    g = np.column_stack([x[k] for k in gates])
    p = np.column_stack([x[k + '_prev'] for k in gates])
    if not np.isin(g, [0, 1]).all() or not np.isin(p, [0, 1]).all():
        raise ValueError("Expected binary gates")
    changed = (g != p).any(axis=1)
    held = ~changed & (g > 0).any(axis=1)
    rows = []
    for group, ids in _group_rows(trace.group, len(trace.X)):
        dt = np.diff(trace.time[ids])
        if (not len(dt) or not (dt > 0).all() or not np.allclose(dt, dt[0], rtol=1e-8, atol=0.)
                or not np.array_equal(g[ids[:-1]], p[ids[1:]])):
            raise ValueError("Check time spacing and previous gate alignment")
        for key in ports:
            current, older = x[key], x[key + '2']
            if not np.array_equal(current[ids[:-1]], older[ids[1:]]):
                raise ValueError("Check port history alignment")
            with np.errstate(over='raise', invalid='raise'):
                v = current[ids]
                estimate = v + (v - older[ids])
            event = (held[ids] & (np.abs(v) > eps_i) & (np.abs(estimate) > eps_i)
                     & ((v > 0) != (estimate > 0)))
            i = np.flatnonzero(event)
            usable = i[(i > 0) & (i < len(ids)-1)]
            actual = v[usable+1]
            strong = np.abs(actual) > eps_i
            bad = strong & ((actual > 0) != (estimate[usable] > 0))
            prior = changed[ids[usable-1]]
            rows.append(dict(group=str(group), port=key[:-5], step_us=float(dt[0]*1e6),
                             events=len(i), missing_context=len(i)-len(usable),
                             weak=int((~strong).sum()), correct=int((strong & ~bad).sum()),
                             opposite=int(bad.sum()), opposite_after_change=int((bad & prior).sum()),
                             opposite_after_hold=int((bad & ~prior).sum())))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--eps-i', type=float, required=True)
    options = parser.parse_args()
    print(json.dumps(audit(Trace.read(options.trace), options.eps_i), indent=2, allow_nan=False))
