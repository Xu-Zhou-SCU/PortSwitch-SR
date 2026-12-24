"""Optional small-current continuation of ungated paths under load."""
import re
import numpy as np

from .guard import _blocked, _held_domain, _mask
from .physics import depth, evaluate, op
from .refine import _cut


def validate_diode(mode):
    if mode not in ('off', 'current', 'overdrive', 'guarded'):
        raise ValueError('Unknown x_diode mode')


def diode_hold(expr, channel, env, y, train, valid, *, mode, support, eps_i, eps_u, max_depth):
    """Learn cuts on fit rows only. A validation disagreement vetoes a candidate."""
    validate_diode(mode)
    held = _held_domain(env)
    ports = [k for k in env if re.fullmatch(r'io\d*_prev', k)]
    gate, i, u = f'G{channel}', f'ice{channel}_prev', f'vce{channel}_prev'
    if (mode == 'off' or held is None or not ports or eps_i <= 0
            or any(k not in env for k in (i, u, 'vfvd'))):
        return expr, []
    # Gate-less paths are allowed. A driven switch can only use this rule while disabled.
    if gate in env:
        held = op('and', held, op('not', op('pos', gate)))
    loaded = op('not', _blocked([op('gt', op('abs', key), eps_i) for key in ports]))
    overdrive = op('sub', op('sub', 0, u), 'vfvd')
    weak = op('and', op('not', op('gt', op('abs', i), eps_i)), op('gt', overdrive, eps_u))
    domain = op('and', op('and', held, loaded), weak)
    mask = _mask(domain, env, y.shape)
    fit, check = train & mask, valid & mask
    n_on, n_off = int((fit & y).sum()), int((fit & ~y).sum())
    if n_on < support or (0 < n_off < support) or not check.any():
        return expr, []
    signal = overdrive if mode == 'overdrive' else op('sub', 0, i)
    q = evaluate(signal, env)
    lo = float(q[fit & ~y].max()) if n_off else 0.
    hi = float(q[fit & y].min())
    if not np.isfinite([lo, hi]).all() or not 0 <= lo < hi:
        return expr, []
    cuts = [('midpoint', _cut(lo, hi))]
    if mode == 'guarded' and n_off:
        # The second cut is also fixed before looking at validation.
        cuts.append(('off_limit', lo))
    wrong = _mask(expr, env, y.shape) != y
    for method, cut in cuts:
        positive = op('gt', signal, cut)
        if np.any((fit | check) & (_mask(positive, env, y.shape) != y)):
            continue
        # Without any observed OFF support only an addition is justified.
        retain = op('and', op('not', domain), expr) if n_off else expr
        rule = op('or', op('and', domain, positive), retain)
        if depth(rule) <= max_depth:
            return rule, [dict(kind='diode', mode=mode, predicate=positive, cut_method=method,
                               action='replace' if n_off else 'add', fit_on=n_on, fit_off=n_off,
                               check_labels=int(check.sum()), fit_gain=int((fit & wrong).sum()),
                               validation_gain=int((check & wrong).sum()))]
    return expr, []


def validate_crossing(policy, enabled):
    if policy not in ('default', 'observed', 'steady'):
        raise ValueError('Unknown crossing_policy')
    if policy != 'default' and enabled is not True:
        raise ValueError('crossing_policy requires x_crossing')


def current_crossing(expr, channel, env, y, train, valid, *, support, eps_i, max_depth,
                     policy='default'):
    """Infer the orientation of an ungated conduction path from completed currents."""
    validate_crossing(policy, True)
    held = _held_domain(env)
    gate, branch = f'G{channel}', f'ice{channel}_prev'
    if held is None or eps_i <= 0 or branch not in env:
        return expr, []
    if gate in env:
        held = op('and', held, op('not', op('pos', gate)))
    reverse = env[branch] < -eps_i
    if policy == 'steady':
        if branch+'2' not in env:
            return expr, []
        # Do not extrapolate across a change of the measured reverse path.
        was_reverse = op('gt', -eps_i, branch+'2')
        is_reverse = op('gt', -eps_i, branch)
        steady = op('not', op('abs', op('sub', was_reverse, is_reverse)))
    ports = [k for k in env if re.fullmatch(r'io\d*_prev', k) and k+'2' in env]
    gates = [k for k in env if re.fullmatch(r'G[1-9]\d*', k) and k != gate]
    positive, negative, matches = [], [], []
    for key in ports:
        i = env[key]
        strong = op('gt', op('abs', key), eps_i)
        estimate = op('add', key, op('sub', key, key+'2'))
        change = op('and', op('gt', op('abs', estimate), eps_i),
                    op('abs', op('sub', op('pos', key), op('pos', estimate))))
        domain = op('and', held, strong)
        for name in gates:
            for enabled in (True, False):
                g = op('pos', name)
                context = op('and', domain, g if enabled else op('not', g))
                mask = _mask(context, env, y.shape)
                fit, check = mask & train, mask & valid
                if (min(int((fit & reverse).sum()), int((fit & ~reverse).sum())) < support
                        or not check.any()):
                    continue
                # Require equivalence in both directions, even away from a crossing.
                for sign in (1, -1):
                    if np.any((fit | check) & ((sign*i > 0) != reverse)):
                        continue
                    event = op('and', context, change)
                    if policy == 'steady':
                        event = op('and', event, steady)
                    direction = op('pos' if sign > 0 else 'neg', estimate)
                    positive.append(op('and', event, direction))
                    negative.append(op('and', event, op('not', direction)))
                    matches.append(dict(port=key, gate=name, enabled=enabled, sign=sign,
                                        fit_labels=int(fit.sum()), check_labels=int(check.sum())))
    if not matches:
        return expr, []
    # Apply only unanimous votes. No vote or contradictory votes keep the original X.
    no_add, no_veto = _blocked(positive), _blocked(negative)
    rule = op('or', op('and', op('not', no_add), no_veto),
              op('and', expr, op('or', op('not', no_add), no_veto)))
    if depth(rule) > max_depth:
        return expr, []
    wrong = _mask(expr, env, y.shape) != y
    miss = _mask(rule, env, y.shape) != y
    if np.any((train | valid) & ~wrong & miss):
        return expr, []
    if policy == 'observed' and not np.any(train & wrong & ~miss):
        return expr, []
    return rule, [dict(kind='crossing', orientations=matches,
                       fit_gain=int((train & wrong & ~miss).sum()),
                       validation_gain=int((valid & wrong & ~miss).sum()))]
