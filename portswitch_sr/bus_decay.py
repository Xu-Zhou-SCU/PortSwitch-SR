"""Optional shared reverse-current predictor for a pair of measured DC rails."""
import numpy as np

from .guard import _mask
from .physics import evaluate, op


def _adjacent(train, groups, time):
    """Require consecutive training samples of a single common sampling period."""
    if groups is None or time is None or len(train) < 2:
        return None
    valid = (groups[1:] == groups[:-1]) & train[:-1] & train[1:]
    dt = np.diff(time)[valid]
    if not dt.size or not (dt > 0).all() or not np.allclose(dt, dt[0], rtol=1e-7, atol=0.):
        return None
    return np.r_[valid, False]


def _estimate(samples, support):
    # Regress the change in slope on the total rail voltage and its increment.
    # This is the only division. The exported inequality is homogeneous.
    if not samples:
        return None
    delta, bus, change, following = np.concatenate(samples, axis=1)
    if delta.size < max(4, support) or not (delta > 0).all():
        return None
    with np.errstate(over='ignore', invalid='ignore'):
        matrix = np.column_stack((np.ones_like(delta), bus/delta, change/delta))
        target = 1. - following/delta
    if not np.isfinite(matrix).all() or not np.isfinite(target).all():
        return None
    scale = np.max(np.abs(matrix), axis=0)
    if not (scale > 0).all():
        return None
    try:
        weights, _, rank, _ = np.linalg.lstsq(matrix/scale, target, rcond=1e-8)
    except np.linalg.LinAlgError:
        return None
    with np.errstate(over='ignore', invalid='ignore'):
        weights = weights/scale
        rms = np.sqrt(np.mean(np.square(matrix @ weights - target)))
    if rank != 3 or not np.isfinite(weights).all() or not np.isfinite(rms):
        return None
    return dict(weights=weights.tolist(), samples=int(delta.size), rms=float(rms),
                minimum=float(change.min()), maximum=float(change.max()))


def bus_proposals(domains, env, y, train, valid, rails, groups, time, support,
                  mode, threshold):
    """Fit once across reverse branches. Return no proposal on incomplete evidence.

    Only the training response uses the following row to retrieve the solved
    current. Inference uses two completed histories and the present commands.
    """
    adjacent = _adjacent(train, groups, time)
    if (adjacent is None or not rails or len(rails) != 2 or len(set(rails)) != 2
            or any(k not in env or k+'2' not in env for k in rails)):
        return {}
    left, right = sorted(rails)
    bus = op('add', left, right)
    change = op('sub', bus, op('add', left+'2', right+'2'))
    voltage, drift = evaluate(bus, env), evaluate(change, env)
    samples = []
    for j, (domain, _, delta) in domains.items():
        current = f'ice{j+1}_prev'
        k = np.flatnonzero(_mask(domain, env, train.shape) & adjacent & y[:, j])
        if not len(k):
            continue
        for name in (left, right, current):
            if not np.array_equal(env[name][k], env[name+'2'][k+1]):
                return {}
        following = env[current][k+1] - env[current][k]
        samples.append(np.array([evaluate(delta, env)[k], voltage[k], drift[k], following]))
    fit = _estimate(samples, support)
    if fit is None:
        return {}
    a, b, c = fit['weights']
    slope = 1. - a
    offset = op('add', op('mul', b, bus), op('mul', c, change))
    if mode == 'bus_guard':
        outside = op('or', op('gt', fit['minimum'], change), op('gt', change, fit['maximum']))
        slope = op('where', outside, 1. - threshold, slope)
        offset = op('where', outside, 0., offset)
    result = {}
    for j, (domain, _, delta) in domains.items():
        current = f'ice{j+1}_prev'
        keep = op('gt', offset, op('add', current, op('mul', slope, delta)))
        mask = _mask(domain, env, train.shape) & (train | valid)
        if np.any(mask & (_mask(keep, env, train.shape) != y[:, j])):
            return {}
        info = dict(kind='decay', mode=mode, rails=[left, right], **fit)
        if mode == 'bus_guard':
            info['fallback'] = threshold
        result[j] = (op('and', domain, keep), op('and', domain, op('not', keep)), info)
    return result
