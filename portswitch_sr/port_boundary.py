"""Estimate a signed current correction close to device switching boundaries.

Only fitting sees the active sets and the next completed measurement. At
replay, two fixed slopes suffice. The same values serve both orientations.
"""
import numpy as np

from .mirror import augment, reversal
from .port_balance import observe
from .port_law import _fields, _maps, predict

_MODES = ('bias', 'history', 'rails', 'joint')
_COUNT = 16


def checked(model):
    options = model['boundary']
    mode = options['mode']
    gains = np.asarray(options['gains'])
    if 'edge' in model or model['schema'] == 'port-law-v6':
        from .port_edge import checked as check_edge
        check_edge(model)
    elif model['schema'] != 'port-law-v5':
        raise ValueError("Invalid boundary calibration")
    if (model['balance']['mode'] != 'signed'
            or mode not in _MODES or gains.shape != (2,) or gains.dtype.kind not in 'iuf'
            or not np.isfinite(gains).all()
            or (mode not in ('bias', 'joint') and gains.any())):
        raise ValueError("Invalid boundary calibration")
    return mode, gains.astype(float)


def _distance(model, gate, states, rhs):
    """Distance along the port memory axis to the nearest voltage inequality."""
    out = np.full(len(rhs), np.inf)
    for pattern in np.unique(gate, axis=0):
        on = pattern.astype(bool)
        rows = np.flatnonzero((gate == pattern).all(axis=1))
        assignments, maps, _ = _maps(model, on, model['law'][0])
        strides = np.cumprod(np.r_[1, np.where(on, 3, 2)[::-1][:-1]])[::-1]
        ids = states[rows].astype(int) @ strides
        if (np.any(ids < 0) or np.any(ids >= len(assignments))
                or not np.array_equal(states[rows], assignments[ids])):
            raise ValueError("Observed state incompatible with gates")
        vmap = maps[ids]
        voltage = np.einsum('ij,ikj->ik', rhs[rows], vmap)
        vf = rhs[rows, 3:4]
        gap = abs(voltage + vf)
        gap[:, on] = np.minimum(gap[:, on], abs(voltage[:, on] - vf))
        sensitivity = abs(vmap[:, :, 2])
        distance = np.divide(gap, sensitivity, out=np.full_like(gap, np.inf),
                             where=sensitivity > 1e-10)
        out[rows] = distance.min(axis=1)
    return out


def _samples(model, x, y, flip):
    rails, v, i, vf, gates, last = _fields(x, model['names'], len(flip))
    i, u, _, _ = observe(model, x, rails, v, i, flip)
    _, diag = predict(model, x, model['step'], diagnostics=True)
    h = diag['memory']
    # Restrict calibration to the initial segment without a parallel load.
    changes = np.flatnonzero(diag['shunt'] > 0)
    end = int(changes[0]) if changes.size else len(i)
    valid = (i*u > 0) & (abs(i) > 1e-6*model['signal'])
    valid[max(0, end-1):] = False
    ids = np.flatnonzero(valid)
    rhs = np.column_stack((rails[ids], h[ids], vf[ids]))
    distance = _distance(model, gates[ids], y[ids], rhs) / abs(i[ids])
    target = i[ids+1] - model['law'][0]*u[ids+1]
    residual = (target-h[ids])/i[ids]
    changed = (gates[ids] != last[ids]).any(axis=1)
    return ids, changed, distance, residual


def calibrate(model, data, mode):
    if mode not in _MODES:
        raise ValueError("Unknown boundary mode")
    gains = [0., 0.]
    evidence = [[], []]
    if mode in ('bias', 'joint'):
        paired = augment(data, model['symmetries'])
        flip = reversal(data.names, data.channels, model['symmetries'])[2]
        count = len(np.unique(data.group))
        for group in range(count):
            pair = []
            for index in (group, group + count):
                rows = paired.group == index
                pair.append(_samples(model, paired.X[rows], paired.y[rows], flip))
            (ids, changed, a, z), (back, toggled, b, w) = pair
            if not np.array_equal(ids, back) or not np.array_equal(changed, toggled):
                raise ValueError("Unpaired boundary samples")
            distance = (a+b)*.5
            for j in (0, 1):
                pool = np.flatnonzero((changed == j) & np.isfinite(distance))
                if len(pool) < _COUNT:
                    continue
                # Common ranking keeps each observation and its mirror together.
                pick = pool[np.argsort(distance[pool], kind='stable')[:_COUNT]]
                errors = (z[pick]+w[pick])*.5
                if distance[pick[0]] <= np.linalg.norm(errors):
                    evidence[j].extend(errors.tolist())
        gains = [float(np.median(values)) if values else 0. for values in evidence]
    config = dict(mode=mode, gains=gains, paired_samples=[2*len(v) for v in evidence])
    result = dict(model, schema='port-law-v5', boundary=config)
    checked(result)
    return result
