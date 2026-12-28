"""Audit conduction under reflection-invariant commands on a development trace.

Run python -m examples.path_support model.json development.npz output.csv.
Counts of open and paired paths refer to time steps. X and S count individual
device decisions. Labels enter only after prediction. No refitting is done.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from portswitch_sr.mirror import reversal
from portswitch_sr.physics import Trace
from portswitch_sr.port_law import _fields, predict, step


def _counts(gates, prior, flip, truth, prediction):
    """Compare gate support, full interruption, and conduction of driven pairs."""
    if not (gates.shape == prior.shape == truth.shape == prediction.shape):
        raise ValueError('Channel arrays must have the same shape')
    flip = np.asarray(flip)
    seq = np.arange(gates.shape[1])
    if (flip.dtype.kind not in "iu" or flip.shape != seq.shape or not np.array_equal(np.sort(flip), seq)
            or not np.array_equal(flip[flip], seq)):
        raise ValueError('Expected an involution of the device columns')
    driven = (gates != 0) & (seq != flip)
    fixed = (gates == gates[:, flip]).all(axis=1) & driven.any(axis=1)
    changed = (gates != prior).any(axis=1)
    actual, estimated = truth > 0, prediction > 0
    off = ~actual.any(axis=1)
    any_on = estimated.any(axis=1)

    def paired(bits):
        return (driven & bits & bits[:, flip]).any(axis=1)

    path, found = paired(actual), paired(estimated)
    wrong = estimated != actual
    state = prediction != truth

    def count(condition):
        return int(np.count_nonzero(fixed & condition))

    def devices(bits):
        return int(np.count_nonzero(fixed[:, None] & bits))

    return dict(rows=len(gates), fixed_rows=int(fixed.sum()),
                changed=count(changed), held=count(~changed),
                all_off=count(off), all_off_false_on=count(off & any_on),
                paired=count(path), other_path=count(~off & ~path),
                paired_false_on=count(~path & found),
                paired_false_off=count(path & ~found),
                unequal_reflected_paths=count((actual != actual[:, flip]).any(axis=1)),
                fixed_x=devices(wrong), fixed_s=devices(state),
                fixed_fp=devices(wrong & estimated), fixed_fn=devices(wrong & actual),
                changed_x=devices(wrong & changed[:, None]),
                held_x=devices(wrong & ~changed[:, None]),
                total_x=int(wrong.sum()), total_s=int(state.sum()))


def summarize(model, x, truth, direct, reflected):
    idx, sign, flip = reversal(model['names'], model['channels'], model['symmetries'])
    if not np.array_equal(direct, reflected[:, flip]):
        raise ValueError('Predicted states disagree after reflection')
    _, _, _, _, gate, last = _fields(x, model['names'], len(flip))
    _, _, _, _, mg, ml = _fields(x[:, idx]*sign, model['names'], len(flip))
    if not (np.array_equal(mg, gate[:, flip]) and np.array_equal(ml, last[:, flip])):
        raise ValueError('Gate or history polarity mismatch')
    out = _counts(gate, last, flip, truth, direct)
    if out != _counts(mg, ml, flip, truth[:, flip], reflected):
        raise ValueError('Reflected path counts disagree')
    return out


def audit(model, trace):
    if (not len(trace.X) or trace.time is None or trace.names != model['names']
            or trace.channels != model['channels']):
        raise ValueError('Expected a matching nonempty timed trace')
    idx, sign, _ = reversal(trace.names, trace.channels, model['symmetries'])
    for g in np.unique(trace.group):
        sel = trace.group == g
        x = trace.X[sel]
        dt = step(trace.time[sel])
        direct = predict(model, x, dt)
        reflected = predict(model, x[:, idx]*sign, dt)
        yield dict(group=int(g), step_us=round(dt*1e6, 6),
                   **summarize(model, x, trace.y[sel], direct, reflected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.model.read_bytes()
    records = list(audit(json.loads(raw), Trace.read(args.trace)))
    meta = dict(model_sha256=hashlib.sha256(raw).hexdigest(),
                data_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest())
    with args.output.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[*records[0], *meta])
        writer.writeheader()
        writer.writerows(dict(**r, **meta) for r in records)


if __name__ == '__main__':
    main()
