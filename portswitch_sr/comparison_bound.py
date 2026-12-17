"""Empirical limits of Boolean corrections on development trajectories.

This diagnostic never constructs a predictor. The minimum uses labels only
to count conflicts among identical, fixed Boolean inputs. It does not bound
rules that use additional measurements, real values or longer histories.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np

from .audit import _conducting, _group_rows
from .physics import Trace, predict


def _signs(value):
    yield value > 0
    yield value < 0


def _measurements(x, names, n):
    """Yield Boolean arrays for completed two-lag histories, in schema order."""
    env = dict(zip(names, x.T))

    def stack(keys):
        try:
            return np.column_stack([env[k] for k in keys])
        except KeyError as exc:
            raise ValueError(f"Missing history {exc.args[0]}") from exc

    def history(keys):
        return tuple(stack([k + lag for k in keys]) for lag in ('_prev', '_prev2'))

    gates = [s for s in names if re.fullmatch(r'G[1-9]\d*', s)]
    if gates:
        for columns in (gates, [k + '_prev' for k in gates]):
            values = stack(columns)
            if not np.isin(values, [0, 1]).all():
                raise ValueError("Expected binary gates")
            yield values > 0
    states = stack([f's{i+1}_prev' for i in range(n)])
    if not np.isin(states, [0, 1, 2]).all():
        raise ValueError("Expected 0/1/2 path histories")
    yield states == 1
    yield states == 2
    current, voltage = [history([f'{kind}{i+1}' for i in range(n)])
                        for kind in ('ice', 'vce')]
    ports = [k[:-5] for k in names if re.fullmatch(r'io\d*_prev', k)]
    lines = history(ports) if ports else None
    for first, older in (current, voltage):
        for j in range(n-1):
            a, b = first[:, j:j+1], first[:, j+1:]
            delta = a-b
            old = older[:, j:j+1]-older[:, j+1:]
            yield from _signs(delta)
            yield from _signs(abs(a)-abs(b))
            yield from _signs(delta+(delta-old))

    for first, older in (current, voltage, lines) if lines else (current, voltage):
        for u in (first, older, first-older, first+(first-older), abs(first)-abs(older)):
            yield from _signs(u)
    if 'vfvd' in env:
        first, older = voltage
        drop = env['vfvd'][:, None]
        for v in (first, older, first+(first-older)):
            yield from _signs(v-drop)
            yield from _signs(v+drop)
    for key in names:
        match = re.fullmatch(r'Udcp(\d+)_prev', key)
        if match:
            first, older = history(['Udcp'+match[1], 'Udcn'+match[1]])
            a, b = first[:, :1]-first[:, 1:], older[:, :1]-older[:, 1:]
            for v in (a, b, a-b, a+(a-b)):
                yield from _signs(v)
    if lines:
        i, j = current
        p, q = lines
        for branches, line in ((i, p), (j, q), (i+(i-j), p+(p-q))):
            for column in line.T:
                yield from _signs(branches-column[:, None])
                yield from _signs(branches+column[:, None])


def _partition(packed, truth, prior, channels):
    # The entire baseline X vector is part of the key. A corrective rule
    # must therefore preserve or flip each bit for the entire class.
    keys = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, idx, size = np.unique(keys, return_inverse=True, return_counts=True)
    idx = idx.ravel()
    by_channel = {}
    for key, y, p in zip(channels, truth.T, prior.T):
        wrong = np.bincount(idx[p != y], minlength=len(size))
        right = size-wrong
        by_channel[key] = dict(
            false_on=int(np.count_nonzero(p & ~y)),
            false_off=int(np.count_nonzero(~p & y)),
            x_errors=int(wrong.sum()),
            minimum_x=int(np.minimum(wrong, right).sum()),
            fixable_without_regression=int(wrong[right == 0].sum()),
            new_if_fix_all=int(right[wrong > 0].sum()),
            conflicting_classes=int(np.count_nonzero((wrong > 0) & (right > 0))))
    totals = {key: sum(item[key] for item in by_channel.values())
              for key in ('false_on', 'false_off', 'x_errors', 'minimum_x',
                          'fixable_without_regression', 'new_if_fix_all')}
    return dict(labels=int(truth.size), classes=int(len(size)), by_channel=by_channel, **totals)


def comparison_bound(data, baseline):
    """Count one-step X conflicts for the supplied, aligned baseline states.

    Group IDs are excluded from the key. The pooled minimum is computed
    separately from each group minimum. Group minima cannot be added to
    infer the exact minimum for a common rule across groups.
    """
    y, p = _conducting(data.y, 'truth'), _conducting(baseline, 'baseline')
    n = y.shape[1]
    x = np.asarray(data.X, dtype=np.float64)
    if (p.shape != y.shape or data.channels != [f'S{i+1}' for i in range(n)]
            or x.shape != (len(y), len(data.names)) or not np.isfinite(x).all()
            or len(set(data.names)) != len(data.names)
            or not all(isinstance(k, str) for k in data.names)):
        raise ValueError("Expected aligned finite data with distinct input names and ordered channels")
    # Pack each block independently. Padding adds only constant zero bits.
    blocks, width = [np.packbits(p, axis=1)], n
    with np.errstate(over='raise', invalid='raise'):
        for value in _measurements(x, data.names, n):
            width += value.shape[1]
            blocks.append(np.packbits(value, axis=1))
    packed = np.column_stack(blocks)
    report = _partition(packed, y, p, data.channels)
    report['bits'] = width
    report['by_group'] = {
        group: _partition(packed[rows], y[rows], p[rows], data.channels)
        for group, rows in _group_rows(data.group, len(y))}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('development', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args(argv)
    model_bytes = options.model.read_bytes()
    model = json.loads(model_bytes)
    source = options.development.read_bytes()
    data = Trace.read(io.BytesIO(source))
    if model['inputs'] != data.names or model['channels'] != data.channels:
        parser.error("Model and development schema must match")
    report = comparison_bound(data, predict(model, data.X))
    report.update(scope='observed_one_step_comparisons',
                  model_sha256=sha256(model_bytes).hexdigest(),
                  data_sha256=sha256(source).hexdigest())
    with options.out.open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
