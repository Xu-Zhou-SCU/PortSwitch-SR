"""Optional X refinements expressed only in gates, static drop and completed histories."""
import math
import re

import numpy as np

from .guard import _blocked, _held_domain, _mask
from .physics import depth, op
from .refine import _cut


def validate_commutation(band, decay, boundary):
    if band not in ('off', 'drop', 'raw'):
        raise ValueError("x_band must be off, drop or raw")
    if decay not in ('off', 'geometric', 'arithmetic', 'harmonic', 'agreement', 'bus', 'bus_guard'):
        raise ValueError("Unknown x_decay mode")
    if type(boundary) is not bool:
        raise ValueError("x_boundary must be a boolean")


def _both(a, b):
    return op('and', a, b)


def _not(a):
    return op('not', a)


def _gt(a, b):
    return op('gt', a, b)


def _forecast(x):
    return op('add', x, op('sub', x, x+'2'))


def _interval(current, rail, y, fit, check, support):
    """Enclose all fit ON ratios, requiring OFF support on both sides."""
    usable = fit | check
    if np.count_nonzero(fit & y) < support or not (check & y).any() or not (check & ~y).any():
        return None
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        ratio = np.divide(abs(current), rail, out=np.zeros_like(current, dtype=float), where=usable)
    if not np.isfinite(ratio[usable]).all():
        return None
    low, high = float(ratio[fit & y].min()), float(ratio[fit & y].max())
    off = ratio[fit & ~y]
    left, right = off[off < low], off[off > high]
    if len(left) + len(right) != len(off) or min(len(left), len(right)) < support:
        return None
    a, b = float(left.max()), float(right.min())
    lo, hi = _cut(a, low), _cut(high, b)
    # Replay the actual multiplication tests, including both strict boundaries.
    z = abs(current[usable])
    with np.errstate(over='ignore'):
        lower, upper = lo*rail[usable], hi*rail[usable]
    if not np.isfinite([lower, upper]).all() or np.any(((z > lower) & (z < upper)) != y[usable]):
        return None
    return dict(lower=lo, upper=hi, margin=min((low-a)/low, (b-high)/b),
                fit_on=int((fit & y).sum()), fit_below=len(left), fit_above=len(right),
                check_on=int((check & y).sum()), check_off=int((check & ~y).sum()))


def _bands(env, y, train, valid, gates, active, disabled, port, rails, mode, support):
    yes, no, decisions = [], [], []
    for gate in gates:
        fall = _both(op('pos', gate+'_prev'), _not(op('pos', gate)))
        domain = _both(fall, _both(active, disabled))
        mask = _mask(domain, env, train.shape)
        best = None
        for name in rails:
            offset = mode == 'drop'
            voltage = env[name] - env['vfvd'] if offset else env[name]
            eligible = mask & (voltage > 0)
            band = _interval(env[port], voltage, y, eligible & train, eligible & valid, support)
            if band is None or (best and best['margin'] >= band['margin']):
                continue
            best = dict(**band, gate=gate, rail=name)
        if best is None:
            continue
        v = op('sub', best['rail'], 'vfvd') if mode == 'drop' else best['rail']
        event = _both(domain, op('pos', v))
        magnitude = op('abs', port)
        inside = _both(_gt(magnitude, op('mul', best['lower'], v)),
                       _gt(op('mul', best['upper'], v), magnitude))
        yes.append(_both(event, inside))
        no.append(_both(event, _not(inside)))
        decisions.append(best)
    if decisions:
        # A simultaneous conflict keeps the unmodified prediction.
        no_yes, no_no = _blocked(yes), _blocked(no)
        return _both(_not(no_yes), no_no), _both(no_yes, _not(no_no)), dict(
            kind='band', mode=mode, port=port, intervals=decisions)


def _decay(env, y, train, valid, held, disabled, mode, support, eps, voltage=False,
           current_domains=None):
    """Use one dimensionless intercept across undriven reverse paths."""
    domains, on, off = {}, [], []
    n_on = n_off = 0
    for j, ungated in enumerate(disabled, 1):
        i, u = f'ice{j}_prev', f'vce{j}_prev'
        if any(k not in env for k in (i, i+'2', u)):
            continue
        change = op('sub', i, i+'2')
        reverse = _both(_gt(-eps, i), _gt(-eps, i+'2'))
        recovering = _both(op('pos', change), _gt(op('sub', 0, u), 'vfvd'))
        domain = _both(_both(held, ungated), _both(reverse, recovering))
        mask = _mask(domain, env, train.shape)
        signal = u if voltage else i
        if voltage:
            if u+'2' not in env:
                continue
            change = op('sub', u, u+'2')
            domain = _both(domain, op('pos', change))
            mask = _mask(domain, env, train.shape)
        fit, check = mask & train, mask & valid
        if not (fit.any() and check.any()):
            continue
        delta = env[signal][fit] - env[signal+'2'][fit]
        numerator = _forecast(signal)
        if voltage:
            numerator = op('add', numerator, 'vfvd')
        with np.errstate(over='ignore'):
            value = env[signal][fit] + delta
            if voltage:
                value += env['vfvd'][fit]
            ratio = value / delta
        if not np.isfinite(ratio).all():
            return {}
        labels = y[:, j-1]
        on.extend(ratio[labels[fit]])
        off.extend(ratio[~labels[fit]])
        n_on += int((check & labels).sum())
        n_off += int((check & ~labels).sum())
        domains[j-1] = (domain, numerator, change)
    if min(len(on), len(off)) < support or min(n_on, n_off) < 1:
        return {}
    lo, hi = float(max(on)), float(min(off))
    if not 0 < lo < hi:
        return {}
    if mode in ('harmonic', 'agreement'):
        threshold = lo / (0.5 + 0.5*(lo / hi))
    elif mode == 'geometric':
        threshold = math.sqrt(lo)*math.sqrt(hi)
    else:
        threshold = _cut(lo, hi)
    if not lo < threshold < hi:
        return {}
    proposals = {}
    for j, (domain, numerator, change) in domains.items():
        keep = _gt(op('mul', threshold, change), numerator)
        mask = _mask(domain, env, train.shape) & (train | valid)
        if np.any(mask & (_mask(keep, env, train.shape) != y[:, j])):
            return {}
        proposals[j] = (_both(domain, keep), _both(domain, _not(keep)),
                        dict(kind='decay', mode=mode, voltage=voltage, lower=lo, upper=hi, threshold=threshold,
                             pooled_fit_on=len(on), pooled_fit_off=len(off),
                             pooled_check_on=n_on, pooled_check_off=n_off))
    if current_domains is not None:
        current_domains.update(domains)
    return proposals


def _boundaries(env, j, held, active, disabled, port, eps):
    gate, i, u = f'G{j}', f'ice{j}_prev', f'vce{j}_prev'
    if gate in env:
        # An ideal enabled pair has no finite voltage interval of nonconduction.
        yield 'ideal', _both(op('pos', gate), _not(op('pos', 'vfvd'))), True
    if not port or any(k not in env for k in (port+'2', i, i+'2', u, u+'2')):
        return
    steady = _both(held, disabled)
    forward = _both(_gt(u, 'vfvd'), _gt(_forecast(u), 'vfvd'))
    same_sign = op('pos', op('mul', port, _forecast(port)))
    yield 'reverse_blocked', _both(steady, _both(forward, same_sign)), False
    idle = _not(_gt(op('abs', port), eps))
    small = _not(_gt(op('abs', i), eps))
    edge = _both(active, _not(held))
    yield 'idle_edge', _both(_both(edge, disabled), _both(_both(idle, small), _gt(u, 'vfvd'))), False
    collapsed = _both(idle, _gt(op('abs', port+'2'), eps))
    reverse = _gt(op('sub', 0, u), 'vfvd')
    sustained = op('or', _gt(op('sub', 0, _forecast(u)), 'vfvd'), collapsed)
    increasing = op('or', idle, _not(_gt(i, i+'2')))
    yield 'reverse_hold', _both(_both(steady, reverse), _both(sustained, increasing)), True


def commutation_x(expressions, env, y, train, valid, *, band, decay, boundary,
                  rails, support, eps_i, max_depth, groups=None, time=None):
    """Apply optional local tests after selection, before the state projection."""
    validate_commutation(band, decay, boundary)
    out = list(expressions)
    logs = [[] for _ in out]
    gates = [k for k in env if re.fullmatch(r'G[1-9]\d*', k)]
    held = _held_domain(env)
    if held is None or 'vfvd' not in env or eps_i <= 0:
        return out, logs
    active = _not(_blocked(gates))
    ports = [k for k in env if re.fullmatch(r'io\d*_prev', k)]
    port = ports[0] if len(ports) == 1 else None
    disabled = [_not(op('pos', f'G{j+1}')) if f'G{j+1}' in env else 1 for j in range(len(out))]
    base = 'agreement' if decay in ('bus', 'bus_guard') else decay
    current_domains = {}
    pooled = (_decay(env, y, train, valid, held, disabled, base, support, eps_i,
                     current_domains=current_domains)
              if decay != 'off' else {})
    if base == 'agreement' and pooled:
        second = _decay(env, y, train, valid, held, disabled, base, support, eps_i, voltage=True)
        pooled = {j: (_both(a, second[j][0]), _both(b, second[j][1]),
                      dict(log, voltage_test=second[j][2]))
                  for j, (a, b, log) in pooled.items() if j in second}
        if decay != base and pooled:
            from .bus_decay import bus_proposals
            domains = {j: current_domains[j] for j in pooled}
            threshold = next(iter(pooled.values()))[2]['threshold']
            pooled = bus_proposals(domains, env, y, train, valid, rails, groups, time,
                                   support, decay, threshold) or pooled
    for j, original in enumerate(expressions):
        proposals = []
        if band != 'off' and rails and port:
            proposal = _bands(env, y[:, j], train, valid, gates, active, disabled[j],
                              port, rails, band, support)
            if proposal:
                proposals.append(proposal)
        if j in pooled:
            proposals.append(pooled[j])
        if boundary:
            for name, domain, positive in _boundaries(env, j+1, held, active, disabled[j], port, eps_i):
                mask = _mask(domain, env, train.shape)
                fit, check = mask & train, mask & valid
                if name == 'ideal':
                    # Explicit extrapolation to the ideal limit. Require examples of
                    # enabled conduction and log actual support at zero drop separately.
                    evidence = (env[f'G{j+1}'] > 0) & y[:, j]
                    if int((train & evidence).sum()) < support or not (valid & evidence).any():
                        continue
                elif int(fit.sum()) < support or not check.any():
                    continue
                if np.any((fit | check) & (y[:, j] != positive)):
                    continue
                proposals.append((domain if positive else 0, 0 if positive else domain,
                                  dict(kind=name, fit_labels=int(fit.sum()), check_labels=int(check.sum()))))
        expr = original
        for add, veto, log in proposals:
            rule = _both(expr, _not(veto)) if veto != 0 else expr
            if add != 0:
                rule = op('or', add, rule)
            if depth(rule) > max_depth:
                continue
            correct = _mask(expr, env, train.shape) == y[:, j]
            miss = _mask(rule, env, train.shape) != y[:, j]
            if np.any((train | valid) & correct & miss):
                continue
            logs[j].append(dict(**log, fit_gain=int((train & ~correct & ~miss).sum()),
                                validation_gain=int((valid & ~correct & ~miss).sum())))
            expr = rule
        out[j] = expr
    return out, logs
