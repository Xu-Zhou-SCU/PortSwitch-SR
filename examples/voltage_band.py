"""Audit the limits of a paired voltage observer without fitting or using labels.

Run python -m examples.voltage_band model.json development.npz output.csv.
Compares each estimated voltage interval with the interval before the signed
correction. Outward movement is measured in the direction of the correction.
The measurement interval is an empirical bound, not a confidence interval.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from portswitch_sr.mirror import reversal
from portswitch_sr.physics import Trace
from portswitch_sr.port_balance import observe
from portswitch_sr.port_law import _fields, step
from portswitch_sr.port_resolution import BAND


def count_limits(u0, r0, u, r):
    """Count expanded limits separately from changed voltage estimates."""
    u0, r0, u, r = values = tuple(np.asarray(a, dtype=float) for a in (u0, r0, u, r))
    if (u0.ndim != 1 or not u0.size or any(a.shape != u0.shape for a in values)
            or not all(np.isfinite(a).all() for a in values) or (r0 < 0).any() or (r < 0).any()):
        raise ValueError("Expected finite vectors of equal length and nonnegative radii")
    scale = np.maximum.reduce([abs(u0), abs(u), r0, r])
    tol = 16*np.finfo(float).eps*scale
    with np.errstate(over='raise', invalid='raise'):
        shift = abs(u-u0)
        # Compare endpoints in displacement coordinates to avoid subtracting
        # large nearly equal rail voltages. Reversal exchanges the two ends.
        dr = r-r0
        outward = shift+dr
        active = shift > tol
        expanded = outward > tol
        double = active & (abs(dr-shift) <= tol)
        pinned = active & (abs(outward) <= tol)
    return dict(rows=int(len(u)), moved=int(active.sum()),
                expanded=int(expanded.sum()), doubled=int(double.sum()),
                pinned=int(pinned.sum()), narrowed=int((dr < -tol).sum()))


def limits(model, x, flip):
    """Use the same learned coefficients for both intervals."""
    rails, v, i, vf, _, last = _fields(x, model['names'], len(flip))

    def band(m):
        current, u, r, *_ = observe(m, x, rails, v, i, flip, resolve_inputs=(vf, last))
        return current, u, r

    i0, u0, r0 = band(dict(model, resolution='trust_square'))
    current, u, r = band(model)
    if not np.array_equal(i0, current):
        raise ValueError('A voltage-only observer changed the current')
    return u0, r0, u, r


def summarize(model, x):
    if model.get('resolution') not in (*BAND, 'orbit_flow', 'budget_clip'):
        raise ValueError('Expected a paired voltage band, orbit_flow or budget_clip observer')
    idx, sign, flip = reversal(model['names'], model['channels'], model['symmetries'])
    a = limits(model, x, flip)
    b = limits(model, x[:, idx]*sign, flip)
    for direct, mirror, polarity in zip(a, b, (-1, 1, -1, 1)):
        if not np.allclose(direct, polarity*mirror, rtol=1e-12, atol=0):
            raise ValueError('Voltage center or radius disagrees after reflection')
    result = count_limits(*a)
    if result != count_limits(*b):
        raise ValueError('Reflected limit counts disagree')
    return result


def audit(model, trace):
    if (not len(trace.X) or trace.time is None or trace.names != model['names']
            or trace.channels != model['channels']):
        raise ValueError('Expected a matching nonempty timed recording')
    for g in np.unique(trace.group):
        sel = trace.group == g
        yield dict(group=int(g), step_us=round(step(trace.time[sel])*1e6, 6),
                   **summarize(model, trace.X[sel]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.model.read_bytes()
    rows = list(audit(json.loads(raw), Trace.read(args.trace)))
    meta = dict(model_sha256=hashlib.sha256(raw).hexdigest(),
                data_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest())
    with args.output.open('x', encoding='utf8', newline='') as f:
        out = csv.DictWriter(f, fieldnames=[*rows[0], *meta])
        out.writeheader()
        out.writerows(dict(**r, **meta) for r in rows)


if __name__ == '__main__':
    main()
