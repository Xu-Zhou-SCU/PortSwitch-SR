"""Infer a trial open-device voltage from measured current and voltage identities."""
from itertools import permutations

import numpy as np

from .guard import _mask
from .physics import evaluate, op

_TOL = np.sqrt(np.finfo(float).eps)


def _i(j):
    return f'ice{j}_prev'


def _u(j):
    return f'vce{j}_prev'


def _and(*items):
    if len(items) == 1:
        return items[0]
    n = len(items)//2
    return op('and', _and(*items[:n]), _and(*items[n:]))


def _identities(env, n, rails, fit, check):
    eligible = [j for j in range(1, n+1) if _i(j) in env and _u(j) in env]
    gated = [j for j in eligible if f'G{j}' in env]
    free = [j for j in eligible if j not in gated]
    rows = fit | check

    def equal(a, b, c):
        scale = max(abs(a[fit]).max(), abs(b[fit]).max(), abs(c[fit]).max())
        return 0 < scale < np.inf and abs(a[rows]+b[rows]-c[rows]).max() <= _TOL*scale

    if len(free) < 2 or len(gated) < 3 or not fit.any():
        return
    # Filter by KCL before looking for matching rail and loop equations.
    for j, k in permutations(gated, 2):
        if _u(j)+'2' not in env:
            continue
        for l in free:
            if not equal(env[_i(j)], env[_i(l)], env[_i(k)]):
                continue
            for r, h in permutations(rails):
                if not equal(env[_u(k)], env[_u(l)], env[r]):
                    continue
                for m in gated:
                    if m in (j, k):
                        continue
                    for z in free:
                        if z != l and equal(env[_u(j)], env[_u(m)], env[_u(l)]+env[_u(z)]):
                            yield j, k, m, l, z, r, h


def _conductance(env, j, fit, check, support):
    u, i, g = env[_u(j)], env[_i(j)], f'G{j}'
    zone = u > 0
    if g in env:
        zone &= env[g+'_prev'] <= 0
    else:
        u = u + env['vfvd']
    if int((zone & fit).sum()) < support or not (zone & check).any():
        return None
    slope = float(np.median(i[zone & fit]/u[zone & fit]))
    rows = zone & (fit | check)
    if (np.isfinite(slope) and slope > 0 and
            np.allclose(slope*u[rows], i[rows], rtol=_TOL, atol=np.finfo(float).eps)):
        return slope


def _calibrate(env, path, held, port, train, valid, eps, support):
    j, k, m, l, z, r, h = path
    slopes = [_conductance(env, t, train, valid, support) for t in (j, k, l)]
    if None in slopes:
        return None
    context = _and(held, op('pos', f'G{j}'), op('pos', f'G{m}'), op('not', op('pos', f'G{k}')),
                   op('gt', op('abs', port), eps), op('gt', _i(j), -eps), op('neg', _i(j)),
                   op('gt', op('sub', 0, 'vfvd'), _u(j)), op('gt', _i(m), eps),
                   op('gt', -eps, _i(z)), op('pos', _u(l)))
    zone = _mask(context, env, train.shape)
    fit = zone & train
    if int(fit.sum()) < support or not (zone & valid).any():
        return None
    vf = env['vfvd']
    design = np.column_stack((abs(env[port])+env[_i(j)], env[h]+vf))
    target = env[_u(m)]-env[_u(z)]-2*vf
    rows = zone & (train | valid)
    if not np.isfinite(design[rows]).all() or not np.isfinite(target[rows]).all():
        return None
    try:
        beta, _, rank, s = np.linalg.lstsq(design[fit], target[fit], rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank != 2 or not np.isfinite(beta).all() or s[-1] <= _TOL*s[0] or beta[0] <= 0:
        return None
    error = float(abs(design[rows] @ beta-target[rows]).max())
    if not np.isfinite(error) or error > _TOL*abs(target[rows]).max():
        return None
    return context, dict(path=list(path), slopes=slopes, coefficients=beta.tolist(),
                         max_error=error, fit_rows=int(fit.sum()))


def _trial(info, port, rate):
    # Solve the local current balance with the target channel on its OFF line.
    *_, r, h = info['path']
    a, c = info['coefficients']
    gj, gk, gl = info['slopes']
    estimate = op('add', port, op('mul', rate, op('sub', port, port+'2')))
    flow = op('add', op('mul', a, op('abs', estimate)),
              op('add', op('mul', c, op('add', h, 'vfvd')), op('mul', 2, 'vfvd')))
    numerator = op('sub', op('sub', op('mul', gk, r), op('mul', gk+gl, flow)),
                   op('mul', gl, 'vfvd'))
    scale = gj+(gk+gl)*(1+a*gj)
    return numerator, scale


def open_paths(env, train, valid, group, y, held, port, rails, eps, support):
    """Require a unique locally identified circuit, exact signs and no X errors."""
    found = {}
    for path in _identities(env, y.shape[1], rails, train, valid):
        result = _calibrate(env, path, held, port, train, valid, eps, support)
        if result:
            found.setdefault(path[0], []).append(result)
    x = env[port]
    same = group[1:] == group[:-1]
    for j, paths in found.items():
        if len(paths) != 1:
            continue
        context, info = paths[0]
        earlier = op('pos', _u(j)+'2')
        for sign, test in [(True, earlier), (False, op('not', earlier))]:
            domain = _and(context, test)
            mask = _mask(domain, env, train.shape)
            fit, check = [np.flatnonzero(mask[:-1] & same & side[:-1] & side[1:])
                          for side in (train, valid)]
            if len(fit) < support or not len(check):
                continue
            with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
                ratios = (x[fit+1]-x[fit])/(x[fit]-env[port+'2'][fit])
            if not np.isfinite(ratios).all() or ratios.min() <= 0 or ratios.max() > 1:
                continue
            rate = float(np.median(ratios))
            numerator, scale = _trial(info, port, rate)
            rows = np.r_[fit, check]
            if not np.isfinite(scale) or not np.array_equal(
                    np.sign(evaluate(numerator, env)[rows]), np.sign(env[_i(j)][rows+1])):
                continue
            off = op('gt', op('mul', scale, 'vfvd'), op('abs', numerator))
            covered = mask & (train | valid)
            if np.any(covered & (_mask(off, env, train.shape) == y[:, j-1])):
                continue
            yield j, (0, _and(domain, off), dict(info, kind='open_path', rate=rate,
                      earlier_positive=sign, fit_pairs=len(fit), check_pairs=len(check),
                      observed_off=int((covered & ~y[:, j-1]).sum())))
