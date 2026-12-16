"""Find opposite-X neighbors under independent relative measurement errors.

The radius is for closed boxes around two labeled observations. It does not
establish non-identifiability at the nominal, unperturbed inputs.
"""
import re

import numpy as np

from .audit import _conducting, _group_rows
from .physics import predict


def _columns(names):
    exact, analog = [], []
    for k, name in enumerate(names):
        if not isinstance(name, str):
            raise ValueError("Expected string feature names")
        if re.fullmatch(r'vfvd|G[1-9]\d*(?:_prev\d*)?|s[1-9]\d*_prev\d*', name):
            exact.append(k)
        elif re.fullmatch(r'[A-Za-z][A-Za-z_0-9]*_prev\d*', name):
            analog.append(k)
        else:
            raise ValueError("Unrecognized trace feature")
    if len(set(names)) != len(names):
        raise ValueError("Expected unique feature names")
    return exact, analog


def _distances(a, b):
    """Compute |a-b|/(|a|+|b|) without overflowing at large magnitudes."""
    hi = np.maximum(abs(a), abs(b))
    lo = np.minimum(abs(a), abs(b))
    scale = np.where(hi == 0, 1., hi)
    with np.errstate(under='ignore'):
        relative = ((hi-lo)/scale) / (1. + lo/scale)
    return np.where((np.signbit(a) != np.signbit(b)) & (hi > 0), 1., relative)


def _closest(X, i, candidates, analog):
    if not len(candidates):
        return None, None, None
    if not analog:
        return int(candidates[0]), 0., None
    a = X[i, analog]
    best, radius, limiting = None, np.inf, None
    for start in range(0, len(candidates), 4096):
        rows = candidates[start:start+4096]
        values = _distances(a, X[np.ix_(rows, analog)])
        radii = values.max(axis=1)
        local = int(np.argmin(radii))
        if radii[local] < radius:
            best, radius = int(rows[local]), float(radii[local])
            limiting = analog[int(np.argmax(values[local]))] if radius else None
    return best, radius, limiting


def ambiguity_report(trace, pred=None, *, model=None, max_rows=250000, max_errors=256):
    """Return one nearest opposite-label witness per misclassified X label.

    Supply one aligned state matrix or a model for one-step prediction. Group,
    gates, gate histories, state histories and vfvd must match exactly. Other
    completed histories vary independently. Correctness is channel-specific.
    Row, channel and feature indices in the JSON-compatible output are zero-based.
    Excess rows or errors cause rejection rather than silent truncation.
    """
    for limit in (max_rows, max_errors):
        if (isinstance(limit, (bool, np.bool_)) or
                not isinstance(limit, (int, np.integer)) or limit <= 0):
            raise ValueError("Expected positive integer diagnostic limits")
    if (pred is None) == (model is None):
        raise ValueError("Supply exactly one of pred and model")
    if len(trace.X) > max_rows:
        raise ValueError("Trace exceeds max_rows")
    X = np.asarray(trace.X)
    truth = _conducting(trace.y, 'truth')
    if (X.ndim != 2 or not X.size or X.dtype.kind not in 'biuf' or
            np.ma.is_masked(trace.X) or X.shape != (len(truth), len(trace.names))):
        raise ValueError("Expected aligned numeric trace inputs")
    X = X.astype(float, copy=False)
    if not np.isfinite(X).all():
        raise ValueError("Expected finite trace inputs")
    if len(trace.channels) != truth.shape[1] or len(set(trace.channels)) != truth.shape[1]:
        raise ValueError("Expected one unique name per channel")
    exact, analog = _columns(trace.names)
    if model is not None:
        if (list(model['inputs']) != list(trace.names) or
                list(model['channels']) != list(trace.channels)):
            raise ValueError("Model columns do not match the trace")
        pred = predict(model, X)
    guess = _conducting(pred, 'pred')
    if guess.shape != truth.shape:
        raise ValueError("Prediction and label shapes must match")
    errors = guess != truth
    if np.count_nonzero(errors) > max_errors:
        raise ValueError("Trace exceeds max_errors")
    witnesses = []
    for _, rows in _group_rows(trace.group, len(truth)):
        for offset, channel in np.argwhere(errors[rows]):
            i, j = int(rows[offset]), int(channel)
            # Rows are source-ordered, so equal distances favor the earliest index.
            mask = (~errors[rows, j]) & (truth[rows, j] != truth[i, j])
            for column in exact:
                mask &= X[rows, column] == X[i, column]
            candidates = rows[mask]
            neighbor, radius, limiting = _closest(X, i, candidates, analog)
            witnesses.append(dict(row=i, channel_index=j, false_on=bool(guess[i, j]),
                                  candidates=len(candidates), neighbor_row=neighbor,
                                  radius=radius, limiting_feature_index=limiting))
    witnesses.sort(key=lambda w: (w['row'], w['channel_index']))
    radii = [w['radius'] for w in witnesses if w['radius'] is not None]
    return dict(rows=len(X), labels=int(truth.size), x_errors=len(witnesses),
                matched=len(radii), unmatched=len(witnesses)-len(radii),
                min_radius=min(radii, default=None), max_radius=max(radii, default=None),
                witnesses=witnesses)
