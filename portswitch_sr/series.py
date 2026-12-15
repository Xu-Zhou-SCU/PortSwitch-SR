"""Fit a voltage residual for pairs of oppositely oriented series devices."""
from itertools import combinations
import re

import numpy as np

from .guard import _mask
from .physics import op, depth, evaluate


def _root(current, voltage, post, order, support):
    """Find a single supported zero of the fitted current response."""
    if (len(current) < max(2*support, order+2) or
            min(int((current > 0).sum()), int((current < 0).sum())) < support):
        return None
    z = voltage / current
    scale = float(z.std())
    if not np.isfinite(scale) or scale <= 0:
        return None
    mean = float(z.mean())
    design = current[:, None] * np.vander((z-mean)/scale, order+1)
    coef, _, rank, sing = np.linalg.lstsq(design, post, rcond=None)
    if rank != order+1 or sing[-1] <= sing[0]*np.sqrt(np.finfo(float).eps):
        return None
    roots = [float(r.real)*scale+mean for r in np.roots(coef) if r.imag == 0]
    inside = [r for r in roots if z.min() < r < z.max()]
    if len(inside) != 1:
        return None
    a = inside[0]
    left, right = int((z < a).sum()), int((z > a).sum())
    if min(left, right) < support:
        return None
    slope = float(np.polyval(np.polyder(coef), (a-mean)/scale) / scale)
    rmse = float(np.linalg.norm(design @ coef-post)/np.sqrt(len(current)))
    if not np.isfinite([slope, rmse]).all() or abs(slope) <= np.finfo(float).eps:
        return None
    # Map the auxiliary fit error to a voltage scale at the root. This is
    # a conservative heuristic, without a distributional coverage guarantee.
    margin = 2*rmse/abs(slope)
    if not np.isfinite(margin):
        return None
    return dict(derivative=slope, fit_rmse=rmse, voltage_margin=margin, root=a, left=left, right=right, condition=float(sing[0]/sing[-1]),
                mean=mean, scale=scale, coefficients=coef.tolist(),
                imin=float(abs(current).min()), imax=float(abs(current).max()),
                zmin=float(z.min()), zmax=float(z.max()))


def _response(port, voltage, edge, group, train, valid, order, support):
    # Row k+1 stores the measured current after the step at k. It is an
    # auxiliary target during identification, never a model input at k.
    def pairs(mask):
        idx = np.flatnonzero(edge[:-1] & mask[:-1] & mask[1:] & (group[:-1] == group[1:]))
        return idx[np.abs(port[idx+1]) < .5*np.abs(port[idx])]
    rows, check = pairs(train), pairs(valid)
    if len(check) < support:
        return None
    fit = _root(port[rows], voltage[rows], port[rows+1], order, support)
    if fit is None:
        return None
    z = (voltage[check]/port[check] - fit['mean'])/fit['scale']
    prediction = port[check] * np.polyval(fit['coefficients'], z)
    error = np.linalg.norm(prediction-port[check+1])
    if not np.isfinite(error) or error >= np.linalg.norm(port[check+1]):
        return None
    return dict(**fit, fit_pairs=len(rows), validation_pairs=len(check),
                validation_rmse=float(error/np.sqrt(len(check))))


def series_veto(expressions, env, y, group, train, valid, *, order, support, eps_i, max_depth):
    """Return joint X expressions and audits. An ambiguous partner or port abstains."""
    out = list(expressions)
    logs = [[] for _ in out]
    ports = [k for k in env if re.fullmatch(r'io\d*_prev', k)]
    if order == 0 or 'vfvd' not in env or len(ports) != 1 or eps_i <= 0:
        return out, logs
    port = ports[0]
    driven = [j for j in range(len(out)) if all(k in env for k in
              (f'G{j+1}', f'G{j+1}_prev', f'ice{j+1}_prev', f'vce{j+1}_prev'))]
    candidates = []
    for a, b in combinations(driven, 2):
        i, j = env[f'ice{a+1}_prev'], env[f'ice{b+1}_prev']
        if np.count_nonzero(train & (abs(i) > eps_i) & (abs(j) > eps_i)) < support:
            continue
        # KCL must hold throughout both windows, including loaded intervals.
        if any(np.any(abs(i[m]+j[m]) > eps_i) for m in (train, valid)):
            continue
        candidates.append((a, b))
    def rise(k):
        name = f'G{k+1}'
        return op('and', op('pos', name), op('not', op('pos', name+'_prev')))
    for a, b in candidates:
        if any(sum(k in pair for pair in candidates) != 1 for k in (a, b)):
            continue
        domain = op('and', op('and', rise(a), rise(b)), op('gt', op('abs', port), eps_i))
        edge = _mask(domain, env, train.shape)
        voltage = op('sub', f'vce{a+1}_prev', f'vce{b+1}_prev')
        # Estimate the zero-current intercept from ideal-drop reference data.
        reference = edge & (env['vfvd'] == 0)
        info = _response(env[port], evaluate(voltage, env), reference, group,
                         train, valid, order, support)
        if info is None:
            continue
        # Bound both the input current magnitude and V/I without dividing at runtime.
        low = op('mul', info['zmin'], port)
        high = op('mul', info['zmax'], port)
        def between(x, lo, hi):
            return op('not', op('or', op('gt', lo, x), op('gt', x, hi)))
        ratio_ok = op('or', between(voltage, low, high), between(voltage, high, low))
        size_ok = between(op('abs', port), info['imin'], info['imax'])
        domain = op('and', domain, op('and', ratio_ok, size_ok))
        residual = op('abs', op('sub', voltage, op('mul', info['root'], port)))
        veto = op('and', domain, op('gt', op('mul', 2, 'vfvd'),
                                    op('add', residual, info['voltage_margin'])))
        mask = _mask(veto, env, train.shape)
        if np.any(mask & (train | valid) & (y[:, a] | y[:, b])):
            continue
        rules = [op('and', out[k], op('not', veto)) for k in (a, b)]
        if max(map(depth, rules)) > max_depth:
            continue
        for k, rule in zip((a, b), rules):
            changed = mask & _mask(out[k], env, train.shape)
            out[k] = rule
            logs[k].append(dict(kind='series', pair=[a+1, b+1], order=order, port=port,
                                fit_gain=int((train & changed).sum()),
                                validation_gain=int((valid & changed).sum()), **info))
    return out, logs
