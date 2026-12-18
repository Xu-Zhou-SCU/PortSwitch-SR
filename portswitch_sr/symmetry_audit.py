"""Offline audit of signed role permutations on development histories.

A preserved observed voltage/current subspace is a necessary screen only.
Zero disagreement on sampled rows does not prove functional equivalence.
"""
from itertools import permutations, product
import re

import numpy as np

from .audit import compare_x
from .physics import predict
from .search import permute


def _schema(names, n):
    if not 2 <= n <= 6:
        raise ValueError("Audit supports 2 through 6 channels")
    ids = set(range(1, n+1))
    gates = sorted(j for j in ids if f'G{j}' in names)
    lines = sorted(k[:-5] for k in names if re.fullmatch(r'io\d*_prev', k))
    if lines == ['io']:
        buses = ['Udcp1', 'Udcn1']
    else:
        buses = ['udc']
        if (not all(re.fullmatch(r'io[1-6][1-6]', k) for k in lines)
                or sorted(int(j) for k in lines for j in k[2:]) != sorted(ids)):
            raise ValueError("Require one io or disjoint ioAB pairs covering all channels")
    fixed = {'vfvd'} | {f'G{j}{lag}' for j in gates for lag in ('', '_prev')}
    fixed.update(f's{j}_prev' for j in ids)
    fields = [buses + [f'vce{j}' for j in sorted(ids)],
              lines + [f'ice{j}' for j in sorted(ids)]]
    lags = {k[k.index('_prev'):] for k in names if '_prev' in k}
    if not 1 <= len(lags) <= 8 or lags != {'_prev'} | {f'_prev{i}' for i in range(2, len(lags)+1)}:
        raise ValueError("Require contiguous completed histories, at most eight lags")
    blocks = {label+lag: [k+lag for k in row]
              for label, row in zip(('voltage', 'current'), fields) for lag in sorted(lags)}
    expected = fixed | {k for row in blocks.values() for k in row}
    if not gates or len(names) != len(expected) or set(names) != expected:
        raise ValueError("Incomplete or unsupported gate, state, bus or branch histories")
    return lines, gates, blocks


def _candidates(n, lines, gates):
    ids = set(range(1, n+1))
    if lines == ['io']:
        passive = sorted(ids-set(gates))
        for a in permutations(gates):
            for b in permutations(passive):
                pi = dict(zip(gates+passive, a+b))
                order = [pi[j] for j in sorted(ids)]
                yield dict(channels=order, ports={}, reverse=[])
                yield dict(channels=order, ports={'Udcp1': 'Udcn1', 'Udcn1': 'Udcp1'}, reverse=lines)
    else:
        for dest in permutations(lines):
            for signs in product((1, -1), repeat=len(lines)):
                pi = {}
                for src, dst, sign in zip(lines, dest, signs):
                    pi.update(zip(map(int, src[2:]), map(int, dst[2:][::sign])))
                if {pi[j] for j in gates} == set(gates):
                    yield dict(channels=[pi[j] for j in sorted(ids)], ports=dict(zip(lines, dest)),
                               reverse=[name for name, sign in zip(lines, signs) if sign < 0])


def _projectors(data, blocks):
    bases = {}
    for key, fields in blocks.items():
        indices = [data.names.index(k) for k in fields]
        if len(data.X) < len(indices):
            raise ValueError("Too few rows for the constraint audit")
        _, s, v = np.linalg.svd(data.X[:, indices], full_matrices=False)
        rank = int((s > 1e-8*s[0]).sum())
        if rank == 0 or rank == len(indices):
            raise ValueError("No identifiable constrained subspace in "+key)
        bases[key] = (indices, v[:rank].T @ v[:rank], rank)
    return bases


def _indices(names, spec, n):
    mapping, _ = permute(names, spec, n)
    terms = [mapping.get(k, k) for k in names]
    indices = [names.index(k if isinstance(k, str) else k[2]) for k in terms]
    signs = [1 if isinstance(k, str) else -1 for k in terms]
    return np.array(indices), np.array(signs)


def _disagreement(base, proposed, truth):
    return dict(labels=int(base.size), on=int(np.count_nonzero(truth)),
                diode=int(np.count_nonzero(truth == 1)), igbt=int(np.count_nonzero(truth == 2)),
                x_diff=int(np.count_nonzero((base > 0) != (proposed > 0))),
                s_diff=int(np.count_nonzero(base != proposed)),
                x_errors=int(np.count_nonzero((truth > 0) != (proposed > 0))),
                s_errors=int(np.count_nonzero(truth != proposed)))


def audit_symmetry(model, data, *, calibration=None):
    """Return signed role maps and one-step disagreements in original channel order.

    Source j reads channel channels[j-1]. A reversed source current changes
    sign after the port lookup at every lag. Identity is included as baseline.
    Optional two-mode calibration adds a second, orientation-aware comparison.
    Keep the original measurements alongside it even if the correction works.
    """
    n = len(data.channels)
    if (model.get('inputs') != data.names or model.get('channels') != data.channels
            or data.channels != [f'S{j+1}' for j in range(n)]
            or data.X.shape != (len(data.y), len(data.names))
            or data.y.shape != (len(data.X), n) or not np.isin(data.y, [0, 1, 2]).all()
            or data.group.shape != (len(data.X),) or not np.isfinite(data.X).all()):
        raise ValueError("Expected a matching finite Trace and model")
    lines, gates, blocks = _schema(data.names, n)
    bases = _projectors(data, blocks)
    candidates, rejected = [], []
    for spec in _candidates(n, lines, gates):
        indices, signs = _indices(data.names, spec, n)
        residuals = {}
        for key, (cols, p, _) in bases.items():
            order = [cols.index(i) for i in indices[cols]]
            other = p[np.ix_(order, order)] * np.outer(signs[cols], signs[cols])
            residuals[key] = float(np.max(np.abs(p-other)))
        bad = [k for k, v in residuals.items() if v > 1e-7]
        if bad:
            rejected.append(dict(**spec, reason="constraint mismatch", blocks=bad,
                                 residual=max(residuals.values())))
        else:
            candidates.append(dict(**spec, residual=max(residuals.values())))
    if len(candidates) > 48:
        raise ValueError("More than 48 survivors, supply more varied development data")
    base = predict(model, data.X)
    for row in candidates:
        indices, signs = _indices(data.names, row, n)
        transformed = data.X[:, indices]*signs
        undo = np.argsort(row['channels'])
        pred = predict(model, transformed)[:, undo]
        if calibration is not None:
            from .modal_orientation import reorient_modal
            adjusted, meta = reorient_modal(model, calibration, row['channels'])
            corrected = pred if meta['orientation'] == 1 else predict(adjusted, transformed)[:, undo]
            row['oriented'] = dict(**meta, **_disagreement(base, corrected, data.y))
            row['oriented']['conduction'] = compare_x(
                data.y, base, corrected, data.channels, data.group)
            row['oriented']['by_channel'] = {
                k: _disagreement(base[:, j], corrected[:, j], data.y[:, j])
                for j, k in enumerate(data.channels)}
        row['conduction'] = compare_x(data.y, base, pred, data.channels, data.group)
        row.update(_disagreement(base, pred, data.y))
        row['by_channel'] = {k: _disagreement(base[:, j], pred[:, j], data.y[:, j])
                             for j, k in enumerate(data.channels)}
        row['reason'] = ('conduction mismatch' if row['x_diff'] else
                         'state mismatch' if row['s_diff'] else 'agrees on supplied rows')
    return dict(rows=len(data.X), groups=len(np.unique(data.group)),
                ranks={k: rank for k, (_, _, rank) in bases.items()},
                candidates=candidates, rejected=rejected)
