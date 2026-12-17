"""Experimental on_8 replay of a calibrated four-trial two-mode port model.

The ordinary scalar graph and its training process are unchanged. This numerical
extension uses completed line-current measurements. Calibration takes a search
archive and training Trace, then returns a JSON-compatible parameter dictionary.
Neither calibration nor inference reads Trace.y. Feedback replaces only discrete
memory, retaining recorded electrical histories.
"""
from copy import deepcopy
import re

import numpy as np

from . import coupled
from .audit import _group_rows
from .modal import _columns
from .underflow import validate_underflow

__all__ = ["calibrate", "predict", "predict_pair"]
_FORMAT = "portswitch-sr/cycles/1"


def _matrix(data, fields):
    names = list(data.names)
    X = np.asarray(data.X)
    if (X.ndim != 2 or not len(X) or X.shape[1] != len(names)
            or len(set(names)) != len(names) or X.dtype.kind not in 'biuf'):
        raise ValueError("Expected a nonempty numeric trace with unique column names")
    pos = {name: j for j, name in enumerate(names)}
    if any(key not in pos for keys in fields.values() for key in keys):
        raise ValueError("Incomplete gate, state or electrical history")
    arrays = {k: X[:, [pos[name] for name in keys]].astype(float, copy=False)
              for k, keys in fields.items()}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Expected finite measurements")
    return arrays


def _recovery_mode(recovery):
    if recovery.get('series'):
        raise ValueError("Series corrections are not supported by cycle replay")
    mode = recovery['mode']
    if mode in ('series', 'series_wide', 'series_trend'):
        return 'paired'
    validate_underflow(mode)
    return mode


def calibrate(archive, train):
    """Align one independent line sensor per voltage block on training data.

    Use the archive for the very same training fold. The data argument must
    exclude evaluation examples. Ambiguous or missing sensor matches fail.
    """
    profile = archive.get('coupled', {})
    raw = profile.get('calibration', {}).get('calibrated_parameters')
    if profile.get('selected') != 4 or profile.get('persistence') != 'half' or not raw:
        raise ValueError("Expected a selected four-trial model with half persistence")
    m = coupled.compile_model(raw)
    fields = dict(_columns(m['ports']))
    names = [name for name in train.names if re.fullmatch(r'io\d*_prev', name)]
    if len(train.channels) != m['ports'] or len(names) != len(m['blocks']):
        raise ValueError("Expected aligned ports and one line sensor per voltage block")
    a = _matrix(train, dict(fields, line=names, line2=[key+'2' for key in names]))
    X = a['line']
    norm = (X*X).sum(axis=0)
    if not np.all(norm > 0):
        raise ValueError("Line sensor missing excitation")
    sensors = []
    for block in m['blocks']:
        coeff = np.zeros(m['ports'])
        coeff[block['ids']] = block['a']
        target = a['i'] @ coeff
        scale = (target @ X)/norm
        error = np.max(abs(target[:, None]-X*scale), axis=0)
        matches = np.flatnonzero((error < 1e-9) & (scale != 0) & np.isfinite(scale))
        if len(matches) != 1:
            raise ValueError("Expected a unique calibrated line-current match")
        j = int(matches[0])
        lag_error = np.max(abs(a['i2'] @ coeff-scale[j]*a['line2'][:, j]))
        if not lag_error < 1e-9:
            raise ValueError("Line-current match failed on the second lag")
        sensors.append(dict(sensor=names[j], scale=float(scale[j]), residual=float(error[j]),
                            second_lag_residual=float(lag_error)))
    if len({r['sensor'] for r in sensors}) != len(sensors):
        raise ValueError("A line sensor cannot serve multiple voltage blocks")
    recovery = archive.get('underflow', {'mode': 'off'})
    _recovery_mode(recovery)
    parameters = {key: np.asarray(value).tolist() for key, value in raw.items()}
    return dict(format=_FORMAT, parameters=parameters, channels=list(train.channels),
                lines=sensors, underflow=deepcopy(recovery))


def _correct(a, fields, recovery):
    """Apply the archived weak-current law before reconstructing either lag."""
    mode = _recovery_mode(recovery)
    if mode == 'off':
        return
    signed = mode in ('polarity', 'paired')
    vf = a['vf'][:, 0]
    for lag in ('', '2'):
        for j, key in enumerate(fields['i'+lag]):
            u, i = a['v'+lag][:, j], a['i'+lag][:, j]
            g = recovery.get('slopes', {}).get(key)
            missing = i == 0
            if g is not None:
                shift = recovery.get('shifts', {}).get(key, 0)
                if not 0 < g < np.inf or shift not in (-1, 0, 1):
                    raise ValueError("Invalid archived leakage law")
                expected = g*(u+shift*vf)
                mask = missing & (u > 2*vf) & (expected <= 2.**-25)
                if signed:
                    mask &= ~np.signbit(i)
                i[mask] = 2.**-26 if mode == 'midpoint' else expected[mask]
            if signed and key in recovery.get('signed', ()):
                i[missing & np.signbit(i) & np.signbit(u) & (vf == 0)] = -2.**-26


def _prepare(params, data):
    if params.get('format') != _FORMAT or list(data.channels) != params.get('channels'):
        raise ValueError("Expected matching cycle parameters and channels")
    m = coupled.compile_model(params['parameters'])
    sensors = params['lines']
    names = [r['sensor'] for r in sensors]
    scale = np.array([r['scale'] for r in sensors], dtype=float)
    if (m['ports'] != len(data.channels) or len(names) != len(m['blocks'])
            or len(set(names)) != len(names) or not np.isfinite(scale).all()
            or (scale == 0).any() or not all(re.fullmatch(r'io\d*_prev', k) for k in names)):
        raise ValueError("Invalid line sensor correspondence")
    fields = dict(_columns(m['ports']))
    a = _matrix(data, dict(fields, line=names, line2=[key+'2' for key in names]))
    _correct(a, fields, params['underflow'])
    values = coupled._inputs(m, a)
    values['previous'] = coupled._state(a['previous'], values['g'].shape)
    values['older'] = coupled.reconstruct_older(m, values)
    values['line'] = a['line']*scale
    values['line2'] = a['line2']*scale
    return m, values


def _project(m, u, i, dc, vf, state, lines, mode):
    """KCL projection with optional local voltage reconstruction."""
    source, exponent, voltage = mode
    G, B = np.asarray(m['G'])[state], np.asarray(m['B'])[state]*vf
    inferred = G*u+B
    current = (i, .5*(i+inferred), inferred, i)[source]
    A = C = D = U = V = 0.
    for t, block in enumerate(m['blocks']):
        r, s = block['w']
        terms = [(w, current[:, j]) for j, w in zip(block['ids'], block['a'])]
        z = lines[:, t] if source == 3 else sum(w*x for w, x in terms)
        power = np.maximum(sum(w*w*x*x for w, x in terms), 1e-28)
        weight = 1/power if exponent == 2 else 1/np.sqrt(power)
        A = A+weight*r*r
        C = C+weight*s*s
        D = D+weight*r*s
        U = U-weight*r*z
        V = V-weight*s*z
    det = A*C-D*D
    if not np.all(np.isfinite(det) & (det > 0)):
        raise ValueError("Singular weighted line-current projection")
    x, y = (C*U-D*V)/det, (A*V-D*U)/det
    if voltage:
        out = np.empty_like(u)
        for block in m['blocks']:
            r, s = block['w']
            top = bot = 0.
            for j, a in zip(block['ids'], block['a']):
                g = G[:, j]
                w = 1/np.maximum(u[:, j]**2, 1e-28) if voltage == 1 else g
                val = u[:, j] if voltage == 1 else -B[:, j]/g
                top = top+a*w*(val-m['bias'][j]*dc)
                bot = bot+a*a*w
            if voltage == 2:
                top = top-(r*x+s*y)
            for j, a in zip(block['ids'], block['a']):
                out[:, j] = m['bias'][j]*dc+a*top/bot
        u = out
    return x, y, u


def _measure(m, a, lag, mode):
    i, u, dc = a['i'+lag], a['v'+lag], a['dc'+lag][:, 0]
    if mode is not None:
        state = a['older' if lag else 'previous']
        x, y, u = _project(m, u, i, dc, a['vf'], state, a['line'+lag], mode)

    def axis(k):
        weights = [row[k] for row in m['T']]
        q = -sum(w*i[:, j] for j, w in enumerate(weights)) if mode is None else (x, y)[k]
        z = sum(w*u[:, j] for j, w in enumerate(weights))
        z -= sum(w*b for w, b in zip(weights, m['bias']))*dc
        return q, z-m['R']*q

    return *axis(0), *axis(1)


def _source(m, prep, a, mode):
    x, u, y, v = _measure(m, a, '', mode)
    xp, up, yp, vp = _measure(m, a, '2', mode)
    A, D, C, *_ = coupled._factors(m, prep, a['previous'], False)
    h, c, s, ch, sh = (m[k] for k in ('h', 'c', 's', 'ch', 'sh'))
    changed = np.any(a['previous'] != a['older'], axis=1)
    bx = np.where(changed, (1+A)*u+D*v, u+up)-(x-xp)*(1/h)
    by = np.where(changed, D*u+(1+C)*v, v+vp)-(y-yp)*(1/h)
    p, q = np.where(changed, A+ch, 1+c), np.where(changed, C+ch, 1+c)
    r, t = np.where(changed, D+sh, s), np.where(changed, D-sh, -s)
    inv = 1/(p*q-r*t)
    ex, ey = (q*bx-r*by)*inv, (p*by-t*bx)*inv
    return x-h*(ch*ex-sh*ey), y-h*(sh*ex+ch*ey), -h*(c*ex-s*ey), -h*(s*ex+c*ey)


def _trial(m, prep, source, state):
    xh, yh, xf, yf = source
    h = m['h']
    A, D, C, f, g, offsets = coupled._factors(m, prep, state, True)
    inv = 1/(A*C-D*D)
    b1, b2 = xh+h*f, yh+h*g
    mx, my = (C*b1-D*b2)*inv, (A*b2-D*b1)*inv
    b1, b2 = mx+xf+h*f, my+yf+h*g
    x, y = (C*b1-D*b2)*inv, (A*b2-D*b1)*inv
    u = np.empty(state.shape)
    for ids, alpha, r, s, d, off in offsets:
        drop = off+d*(r*x+s*y)
        for j, coeff in zip(ids, alpha):
            u[:, j] = m['bias'][j]*prep[8]-coeff*drop
    return u


def _thresholds(m, a):
    p, gate = a['previous'], a['g']
    low, high = (v*a['vf'] for v in m['bounds'])
    stable = (p == a['older']) & (gate == a['gp'])
    return low, high, low*np.where(stable & (p == 1), .5, 1.), high*np.where(stable & (p == 2), .5, 1.)


def _decide(u, low, high, gate):
    return np.where(u < low, 1, np.where(u > high, 2*gate, 0)).astype(np.int8)


def _run(m, a, mode=None):
    prep = coupled._prepare(m, a)
    source = _source(m, prep, a, mode)
    low, high, lower, upper = _thresholds(m, a)
    g = a['g']
    path = [np.where(g == a['gp'], a['previous'], 2*g)]
    for _ in range(4):
        u = _trial(m, prep, source, path[-1])
        path.append(_decide(u, low, high, g))
    return _decide(u, lower, upper, g), path, source


def _take(a, index):
    return {k: v[index] for k, v in a.items()}


def _periods(path):
    period = np.zeros(len(path[-1]), dtype=np.int8)
    for lag in range(4, 0, -1):
        period[np.all(path[-1] == path[4-lag], axis=1)] = lag
    return period


def _roots(m, a, source, last, moving):
    """Enumerate allowed states on moving ports only, first port fastest."""
    radix = np.where(moving, 2+a['g'], 1)
    # At least thirteen varying ports already exceed the enumeration cap.
    counts = np.prod(np.where(moving.sum(axis=1)[:, None] <= 12, radix, 1),
                     axis=1, dtype=np.int64)
    counts[(moving.sum(axis=1) > 12) | (counts > 4096)] = 0
    found = np.zeros(len(moving), dtype=bool)
    winners = last.copy()
    if not counts.any():
        return found, winners
    low, high = _thresholds(m, a)[2:]
    # Work in batches even if a large number of rows have expensive cycles.
    stop = np.cumsum(counts)
    start = stop-counts
    for first in range(0, int(stop[-1]), 4096):
        ids = np.arange(first, min(first+4096, stop[-1]))
        row = np.searchsorted(stop, ids, side='right')
        remaining = ids-start[row]
        candidate = last[row].copy()
        for j in range(last.shape[1]):
            size = radix[row, j]
            candidate[:, j] = np.where(size > 1, remaining % size, candidate[:, j])
            remaining //= size
        prep = coupled._prepare(m, _take(a, row))
        u = _trial(m, prep, tuple(x[row] for x in source), candidate)
        final = _decide(u, low[row], high[row], a['g'][row])
        good = np.flatnonzero((final == candidate).all(axis=1) & ~found[row])
        target, positions = np.unique(row[good], return_index=True)
        winners[target] = candidate[good[positions]]
        found[target] = True
    return found, winners


def _resolve(m, a, path, period, source, out):
    # Collect strict path masks over exactly the terminal cycle.
    mask = np.zeros_like(out)
    for lag in range(1, 5):
        mask |= np.where(period[:, None] >= lag, 1 << path[4-lag], 0).astype(np.int8)
    moving = (mask & (mask-1)) != 0
    found, winners = _roots(m, a, source, path[-1], moving)
    out[found] = winners[found]
    p, gate = a['previous'], a['g']
    stable = (p != 0) & (p == a['older']) & (gate == a['gp'])
    eligible = moving & ~found[:, None] & (out == 0)
    persistent = eligible & stable & ((mask & 1) != 0) & ((p != 2) | (gate == 1))
    out[persistent] = np.where(mask[persistent] & 4, 2, 1)

    # Four current sources and two weights, then two voltage reconstructions
    # with two current sources. Only OFF -> a unanimous conducting path.
    modes = [(kind, power, 0) for kind in range(4) for power in (2, 1)]
    modes += [(kind, 2, voltage) for voltage in (1, 2) for kind in (0, 1)]
    pending = eligible & ~stable
    rows = np.flatnonzero(pending.any(axis=1))
    if not len(rows):
        return out
    subset = _take(a, rows)
    proposal = _run(m, subset, modes[0])[0]
    agree = pending[rows] & (proposal != 0)
    for mode in modes[1:]:
        if not agree.any():
            return out
        agree &= _run(m, subset, mode)[0] == proposal
    out[rows] = np.where(agree, proposal, out[rows])
    return out


def _batch(m, a):
    out, path, source = _run(m, a)
    period = _periods(path)
    rows = np.flatnonzero(period >= 2)
    if len(rows):
        out[rows] = _resolve(m, _take(a, rows), [x[rows] for x in path], period[rows],
                             tuple(x[rows] for x in source), out[rows])
    return out


def _feedback(m, a, groups, one):
    """Propagate only changed memory rows until the causal chain settles."""
    same = np.ones(len(one)-1, dtype=bool)
    for _, ids in _group_rows(groups, len(one)):
        if ids[-1]-ids[0]+1 != len(ids):
            raise ValueError("Feedback requires contiguous groups")
        if ids[0]:
            same[ids[0]-1] = False
    out = one.copy()
    rows = 1+np.flatnonzero(same & (out[:-1] != a['previous'][1:]).any(axis=1))
    while len(rows):
        subset = _take(a, rows)
        subset['previous'] = out[rows-1]
        revised = _batch(m, subset)
        changed = rows[(out[rows] != revised).any(axis=1)]
        out[rows] = revised
        changed = changed[changed < len(out)-1]
        rows = 1+changed[same[changed]]
    return out


def predict(params, data, *, feedback=False):
    """Return an int8 path matrix. Reset feedback at each group boundary."""
    if type(feedback) is not bool:
        raise ValueError("feedback must be boolean")
    if feedback:
        return predict_pair(params, data)[1]
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        m, a = _prepare(params, data)
        return _batch(m, a)


def predict_pair(params, data):
    """Return (one_step, feedback) without evaluating the first pass twice."""
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        m, a = _prepare(params, data)
        one = _batch(m, a)
        return one, _feedback(m, a, data.group, one)
