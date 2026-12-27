"""Audit one frozen split-bus model across an entire recorded evaluation set.

    python -m examples.port_pressure model.json test.npz measurements.json

This never refits or ranks models. Group boundaries reset the state. Each
format is scored independently, with full counts over all devices and groups.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from examples.compare_fits import fields, quant, variants
from portswitch_sr.mirror import reversal
from portswitch_sr.physics import Trace
from portswitch_sr.port_law import predict, step


def measurements(x, names):
    yield from variants(x, names)
    subsets = fields(names)
    for name in ('current', 'voltage'):
        for suffix, fmt in (('16', 'binary16'), ('4', 'sig4')):
            copy = x.copy()
            for j in subsets[name]:
                copy[:, j] = quant(x[:, j], fmt)
            yield name+suffix, copy


def unit_sweep(x, names):
    """Round in eight equivalent unit systems, then restore the original units.

    The sweep spans one binary or decimal exponent interval. Both voltage
    and current use the same positive conversion. Gates, state and time
    retain their recorded values. The zero shift is the original stress case.
    """
    inputs = fields(names)['both']
    for label, fmt, radix in [('fp16', 'binary16', 2.), ('sig4', 'sig4', 10.)]:
        for k in range(8):
            scale = radix**(-k/8)
            copy = np.array(x, dtype=np.float64, copy=True)
            for j in inputs:
                copy[:, j] = quant(copy[:, j]*scale, fmt)/scale
            if not np.isfinite(copy).all():
                raise ValueError("Non-finite converted observation")
            yield f'{label}_unit{k}', copy


def audit(model, trace, *, sweep=False):
    if trace.time is None or trace.names != model['names'] or trace.channels != model['channels']:
        raise ValueError("Expected recorded times and the same input and device order as training")
    idx, sign, flip = reversal(trace.names, trace.channels, model['symmetries'])
    state = [trace.names.index(f's{j+1}_prev') for j in range(len(flip))]
    groups = [(g, trace.group == g) for g in np.unique(trace.group)]
    steps = {step(trace.time[mask]) for _, mask in groups}
    if len(steps) != 1:
        raise ValueError("Supply each simulation step as its own complete evaluation set")
    dt = steps.pop()
    result = []
    generate = unit_sweep if sweep else measurements
    for fmt, values in generate(trace.X, trace.names):
        totals = {}
        for group, mask in groups:
            x, y = values[mask], trace.y[mask]
            reference = predict(model, x, dt)
            for view, inputs in (('direct', x), ('mirror', x[:, idx]*sign)):
                raw = reference if view == 'direct' else predict(model, inputs, dt)
                feedback = inputs.copy()
                feedback[1:, state] = raw[:-1]
                for mode, out in (('one_step', raw), ('feedback', predict(model, feedback, dt))):
                    if view == 'mirror':
                        out = out[:, flip]
                    table = totals.setdefault((view, mode), dict(
                        precision=fmt, view=view, mode=mode, labels=0, fp=0, fn=0, s=0,
                        x_difference=0, s_difference=0, devices=[]))
                    table['x_difference'] += int(((reference > 0) != (out > 0)).sum())
                    table['s_difference'] += int((reference != out).sum())
                    for j, channel in enumerate(trace.channels):
                        true, actual = y[:, j], out[:, j]
                        counts = dict(labels=len(true), fp=int(((true == 0) & (actual > 0)).sum()),
                                      fn=int(((true > 0) & (actual == 0)).sum()),
                                      s=int((true != actual).sum()))
                        for key, count in counts.items():
                            table[key] += count
                        table['devices'].append(dict(group=group.item(), channel=channel, **counts))
        for row in totals.values():
            x = row['fp'] + row['fn']
            row.update(x=x, grade='zero' if x == 0 else 'tolerance' if x <= 9 else 'over')
            result.append(row)
    return dict(source_seconds=model['step'], target_seconds=dt, conditions=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-sweep', action='store_true',
                        help='Run sixteen joint rounding checks across measurement units')
    for name in ('model', 'trace', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raw = args.model.read_bytes()
    report = audit(json.loads(raw), Trace.read(args.trace), sweep=args.unit_sweep)
    report['model_sha256'] = sha256(raw).hexdigest()
    report['data_sha256'] = sha256(args.trace.read_bytes()).hexdigest()
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    if any(row['x_difference'] or row['s_difference'] for row in report['conditions']):
        raise SystemExit("Prediction mismatch. Inspect the saved report.")


if __name__ == '__main__':
    main()
