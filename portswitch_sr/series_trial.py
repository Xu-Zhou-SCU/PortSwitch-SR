"""Optional two-sample voltage projection for return commutations.

Circuit identities and ON resistances are verified on completed histories.
The signed voltage discrepancy across two different samples is a hypothesis
about the returning path, not a simultaneous KVL equation. In particular,
a zero-drop fit cannot establish the positive-drop deadband empirically.
"""
import numpy as np

from .guard import _mask
from .open_path import _and, _i, _identities, _u
from .physics import evaluate, op


def _resistance(env, j, positive, fit, check, eps, support):
    """Estimate a single ON slope from all strong observations of its polarity."""
    i, u, vf = env[_i(j)], env[_u(j)], env['vfvd']
    if positive:
        zone = (env[f'G{j}_prev'] > 0) & (i > eps) & (u > vf)
        drop = u - vf
    else:
        zone = (i < -eps) & (u < -vf)
        drop = u + vf
    learn = zone & fit
    audit = zone & check
    if int(learn.sum()) < support or not audit.any():
        return None
    with np.errstate(over='ignore', invalid='ignore'):
        resistance = float(np.median(drop[learn] / i[learn]))
        rows = learn | audit
        error = float(abs(drop[rows] - resistance*i[rows]).max())
        scale = float(abs(drop[learn]).max())
    if (not np.isfinite([resistance, error, scale]).all() or resistance <= 0 or
            scale <= 0 or error > np.sqrt(np.finfo(float).eps)*scale):
        return None
    return dict(resistance=resistance, max_error=error, fit=int(learn.sum()), check=int(audit.sum()))


def _return(path, eps):
    j, k, m, l, *_ = path
    # The common gated branch remains active while the other two gates exchange.
    return _and(op('pos', f'G{j}_prev'), op('pos', f'G{j}'),
                op('pos', f'G{k}_prev'), op('not', op('pos', f'G{k}')),
                op('not', op('pos', f'G{m}_prev')), op('pos', f'G{m}'),
                op('gt', _i(j), eps), op('gt', _i(j)+'2', eps),
                op('gt', -eps, _i(l)+'2'), op('pos', _i(l)), op('gt', eps, _i(l)),
                op('gt', _u(l), 'vfvd'), op('gt', op('sub', 0, 'vfvd'), _u(l)+'2'))


def _project(j, l, fraction):
    # D = present driver drop - previous excess of diode over driver drop.
    # A trial series current D/(Rj+Rl) contributes Rj times that current.
    previous = op('add', _u(j)+'2', _u(l)+'2')
    return op('mul', fraction, op('add', _u(j), previous))


def series_trials(env, train, valid, group, y, rails, eps, support, mode):
    """Yield OFF-only symbolic proposals using gates and two local histories.

    'project' permits extrapolation from an observed return domain without
    direct OFF examples. 'supported' also requires deadband observations in
    both windows. No adjacency lookup, post-step response or port current is
    used. The group argument is accepted for the response operator interface.
    """
    if mode not in ('project', 'supported'):
        raise ValueError("Unknown series trial mode")
    if (eps <= 0 or support < 1 or 'vfvd' not in env or not train.any() or
            not valid.any() or not rails or any(r not in env for r in rails)):
        return
    paths = {}
    for path in _identities(env, y.shape[1], rails, train, valid):
        paths.setdefault(path[3], []).append(path)
    for l, matches in paths.items():
        if len(matches) != 1:
            continue
        path = matches[0]
        j, k, m = path[:3]
        required = [f'G{t}_prev' for t in (j, k, m)] + [_i(j)+'2', _i(l)+'2', _u(l)+'2']
        if any(key not in env for key in required):
            continue
        domain = _return(path, eps)
        active = _mask(domain, env, train.shape)
        fit, check = train & active, valid & active
        if int(fit.sum()) < support or not check.any():
            continue
        driver = _resistance(env, j, True, train, valid, eps, support)
        diode = _resistance(env, l, False, train, valid, eps, support)
        if driver is None or diode is None:
            continue
        rj, rl = driver['resistance'], diode['resistance']
        fraction = rj / (rj + rl)
        if not 0 < fraction < 1:
            continue
        voltage = _project(j, l, fraction)
        rows = fit | check
        if not np.isfinite(evaluate(voltage, env)[rows]).all():
            continue
        # Only positive mismatch opposes the old negative-current path.
        # At zero or beyond the weak drop region defer to the original rule.
        window = _and(op('pos', voltage), op('gt', 'vfvd', voltage))
        hit = _mask(window, env, train.shape)
        if np.any(rows & (hit == (y[:, l-1] != 0))):
            continue
        off_fit, off_check = int((fit & hit).sum()), int((check & hit).sum())
        supported = off_fit >= support and off_check > 0
        if mode == 'supported' and not supported:
            continue
        info = dict(kind='series_trial', mode=mode, path=list(path), driver=driver, diode=diode,
                    fraction=fraction, fit=int(fit.sum()), check=int(check.sum()),
                    fit_off=off_fit, check_off=off_check, supported=supported)
        yield l, (0, _and(domain, window), info)
