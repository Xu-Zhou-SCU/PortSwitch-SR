"""Replay two frozen models under the same binary16 history storage policy.

Run on a validation trajectory excluded from both fits. Group boundaries
reset the state recursion. No present electrical solution is synthesized.
"""
import argparse
from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np

from portswitch_sr.audit import compare_x
from portswitch_sr.physics import Trace, predict, recursive_predictions


def store_history(trace, *, quantize='both', clear_sign='none'):
    """Round only historical port voltages and currents, then widen to double."""
    choices = ('voltage', 'current', 'both')
    if quantize not in choices or clear_sign not in ('none', *choices):
        raise ValueError("Unknown measurement selection")
    if quantize != 'both' and clear_sign not in ('none', quantize):
        raise ValueError("Cannot clear signs on unquantized fields")
    x = np.array(trace.X, dtype=float, copy=True)
    counts = {}
    patterns = {'voltage': r'(?:vce\d+|Udcp\d+|Udcn\d+|udc)_prev\d*',
                'current': r'(?:ice\d+|io\d*)_prev\d*'}
    for role, pattern in patterns.items():
        if quantize not in ('both', role):
            continue
        cols = [k for k, name in enumerate(trace.names) if re.fullmatch(pattern, name)]
        if not cols:
            raise ValueError(f"No supported {role} histories")
        original = x[:, cols]
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            stored = original.astype(np.float16).astype(float)
        if not np.isfinite(stored).all():
            raise ValueError("Nonfinite binary16 measurement")
        underflow = (stored == 0) & (original != 0)
        negative = (stored == 0) & np.signbit(stored)
        clear = clear_sign in (role, 'both')
        counts[role] = dict(columns=[trace.names[k] for k in cols],
                            underflow=int(underflow.sum()),
                            negative_zeros=int(negative.sum()),
                            cleared=int(negative.sum()) if clear else 0)
        if clear:
            stored[negative] = 0.
        x[:, cols] = stored
    return replace(trace, X=x), counts


def audit(trace, control, candidate, quantize='both', clear_sign='none'):
    if any(m['inputs'] != trace.names or m['channels'] != trace.channels
           for m in (control, candidate)):
        raise ValueError("Input or output schema mismatch")
    starts = np.r_[0, np.flatnonzero(trace.group[1:] != trace.group[:-1])+1]
    if len(starts) != len(np.unique(trace.group)):
        raise ValueError("Keep each trajectory contiguous")
    data, counts = store_history(trace, quantize=quantize, clear_sign=clear_sign)
    out = dict(quantize=quantize, clear_sign=clear_sign, measurements=counts,
               history_sha256=hashlib.sha256(data.X.astype('<f8').tobytes()).hexdigest())
    for name, replay in [('one_step', lambda m, d: predict(m, d.X)),
                         ('feedback', recursive_predictions)]:
        old, new = replay(control, data), replay(candidate, data)
        result = compare_x(data.y, old, new, data.channels, data.group)
        result['s_errors'] = int((data.y != new).sum())
        result['prediction_sha256'] = hashlib.sha256(new.tobytes()).hexdigest()
        out[name] = result
    out['candidate_zero_on_measured_x'] = all(
        out[mode]['x_errors'] == 0 for mode in ('one_step', 'feedback'))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('control', 'candidate', 'trace'):
        p.add_argument(key, type=Path)
    p.add_argument('--group', help='Evaluate one held group ID in the trace')
    choices = ['both', 'voltage', 'current']
    p.add_argument('--quantize', choices=choices, default='both')
    p.add_argument('--clear-sign', choices=['none', *choices], default='none')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--require-zero-x', action='store_true')
    args = p.parse_args()
    blobs = {k: getattr(args, k).read_bytes() for k in ('control', 'candidate', 'trace')}
    trace = Trace.read(BytesIO(blobs['trace']))
    if args.group is not None:
        matches = [g for g in np.unique(trace.group) if str(g) == args.group]
        if len(matches) != 1:
            p.error("Missing or ambiguous group ID")
        ix = np.flatnonzero(trace.group == matches[0])
        if np.any(np.diff(ix) != 1):
            p.error("Selected trajectory must be contiguous")
        trace = replace(trace, X=trace.X[ix], y=trace.y[ix], group=trace.group[ix],
                        time=None if trace.time is None else trace.time[ix])
    report = audit(trace, json.loads(blobs['control']), json.loads(blobs['candidate']),
                   args.quantize, args.clear_sign)
    report['source_sha256'] = {k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()}
    with args.out.open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for mode in ('one_step', 'feedback'):
        r = report[mode]
        print(mode, 'X errors', r['x_errors'], 'fixed', r['fixed'], 'new', r['regressed'])
    if args.require_zero_x and not report['candidate_zero_on_measured_x']:
        p.exit(1, "Candidate failed the measured X constraint.\n")


if __name__ == '__main__':
    main()
