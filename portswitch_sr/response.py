"""Optional symbolic tests of blocking voltage, return paths and OFF conductance."""
from itertools import combinations
import re

import numpy as np

from .guard import _blocked, _held_domain, _limited_voltage, _mask
from .physics import depth, op
from .refine import _contexts


def validate_response(edge, loop, leakage, weak, rebalance, opened,
                      open_mode='base', path_response='off', series_trial='off',
                      coupled_mode='off'):
    if series_trial not in ('off', 'supported', 'project'):
        raise ValueError("Unknown x_series_trial mode")
    if coupled_mode not in ('off', 'single', 'search', 'rotation', 'four', 'six'):
        raise ValueError("Unknown x_coupled mode")
    if open_mode not in ('base', 'delta') or (open_mode == 'delta' and opened is not True):
        raise ValueError("x_open_mode must be base or delta (delta needs x_open_path)")
    if path_response not in ('off', 'guarded', 'maximum'):
        raise ValueError("Unknown x_path_response mode")
    if type(rebalance) is not bool or type(opened) is not bool:
        raise ValueError("x_rebalance and x_open_path must be booleans")
    if type(weak) is not bool:
        raise ValueError("x_weak_decay must be a boolean")
    if edge not in ('off', 'point', 'guarded', 'veto'):
        raise ValueError("Unknown x_response mode")
    if loop not in ('off', 'supported', 'project'):
        raise ValueError("Unknown x_loop mode")
    if leakage not in ('off', 'both', 'physical'):
        raise ValueError("Unknown x_leakage mode")


def _and(x, y):
    return op('and', x, y)


def _not(x):
    return op('not', x)


def _above(x, y):
    return op('gt', x, y)


def _pairs(selected, fit, group):
    # Row k+1 contains the post-step measurement at k. It is used only as a
    # response on consecutive rows of the same training window.
    return np.flatnonzero(selected[:-1] & fit[:-1] & fit[1:] & (group[:-1] == group[1:]))


def _linear(features, voltage, rows, support):
    if len(rows) < max(support, len(features)+1):
        return None
    design = np.column_stack([v[rows] for v in features])
    target = voltage[rows+1]
    if not np.isfinite(design).all() or not np.isfinite(target).all():
        return None
    try:
        beta, _, rank, s = np.linalg.lstsq(design, target, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < design.shape[1] or s[-1] <= np.sqrt(np.finfo(float).eps)*s[0]:
        return None
    rmse = float(np.linalg.norm(design @ beta - target) / np.sqrt(len(rows)))
    if not np.isfinite(beta).all() or not np.isfinite(2*rmse):
        return None
    return beta.tolist(), rmse, float(s[0]/s[-1])


def _edge(env, group, train, valid, y, j, port, rails, eps, support, mode):
    voltage, gate = f'vce{j}_prev', f'G{j}'
    if voltage not in env or not rails:
        return
    current = env[port]
    features = [current, env[rails[0]], env[rails[1]], current-env[port+'2']]
    inputs = [port, *rails, op('sub', port, port+'2')]
    loaded = _above(op('abs', port), eps)
    if gate in env:
        loaded = _and(loaded, _not(op('pos', gate)))
    for edge in _contexts(env):
        if edge is None:
            continue
        domain = _and(loaded, edge)
        active = _mask(domain, env, y.shape)
        fit, check = active & train, active & valid
        if (int((fit & y).sum()) < support or not (check & y).any()
                or not (check & ~y).any()):
            continue
        rows = _pairs(active & ~y, train, group)
        fit_info = _linear(features, env[voltage], rows, support)
        if fit_info is None:
            continue
        weights, rmse, condition = fit_info
        terms = [op('mul', a, k) for a, k in zip(weights, inputs)]
        prediction = op('add', op('add', *terms[:2]), op('add', *terms[2:]))
        residual = op('add', prediction, 'vfvd')
        # Even with abstention, require the unguarded separator to be exact.
        decision = _mask(op('neg', residual), env, y.shape)
        if np.any((fit | check) & (decision != y)):
            continue
        margin = 0. if mode == 'point' else 2*rmse
        add = 0 if mode == 'veto' else _and(domain, _above(-margin, residual))
        veto = _and(domain, _above(residual, margin))
        yield add, veto, dict(kind='response', mode=mode, edge=edge, coefficients=weights,
                              voltage_rmse=rmse, margin=margin, condition=condition,
                              pairs=len(rows), fit_on=int((fit & y).sum()),
                              fit_off=int((fit & ~y).sum()), check_on=int((check & y).sum()),
                              check_off=int((check & ~y).sum()))


def _directions(current, other, port, train, valid, eps, support):
    """Infer orientation only when both paths agree on both polarities."""
    for mask, count in [(train, support), (valid, 1)]:
        if min(int((mask & (port > eps)).sum()), int((mask & (port < -eps)).sum())) < count:
            return None
    m = (train | valid) & (abs(port) > eps)
    for sign in (1, -1):
        if (np.array_equal(current[m] < -eps, sign*port[m] > 0)
                and np.array_equal(other[m] < -eps, sign*port[m] < 0)):
            return sign
    return None


def _loops(env, train, valid, y, held, port, eps, support, mode):
    """Identify voltage loops without supplying a diode or bridge-arm map."""
    available = [k for k in range(1, y.shape[1]+1) if f'vce{k}_prev' in env]
    gated = [k for k in available if f'G{k}' in env]
    free = [k for k in available if k not in gated and f'ice{k}_prev' in env]
    found = {}
    x = env[port]
    for j, l in combinations(free, 2):
        u, v = f'vce{j}_prev', f'vce{l}_prev'
        for a, b in combinations(gated, 2):
            p, q = f'vce{a}_prev', f'vce{b}_prev'
            domain = _and(held, _and(op('pos', f'G{a}'), op('pos', f'G{b}')))
            mask = _mask(domain, env, train.shape)
            sign = _directions(env[f'ice{j}_prev'], env[f'ice{l}_prev'], x,
                               mask & train, mask & valid, eps, support)
            if sign is None:
                continue
            rows = train | valid
            scale = max(float(abs(env[k][rows]).max()) for k in (u, v, p, q))
            delta = (env[u][rows]+env[v][rows]) - (env[p][rows]+env[q][rows])
            error = float(abs(delta).max())
            if not scale or not np.isfinite(error) or error > 128*np.finfo(float).eps*scale:
                continue
            for target, first, second, sigma in [(j, u, v, sign), (l, v, u, -sign)]:
                info = dict(kind='loop', mode=mode, voltages=[first, second, p, q],
                            orientation=sigma, max_imbalance=error)
                found.setdefault(target, []).append((domain, info))
    for j, matches in found.items():
        if len(matches) != 1:
            continue
        domain, info = matches[0]
        u, v = info['voltages'][:2]
        directed = op('mul', info['orientation'], port)
        trend = op('add', port, op('sub', port, port+'2'))
        moving = _above(op('mul', info['orientation'], trend), eps)
        polar = op('or', op('neg', u), op('neg', v))
        reverse = _and(polar, _above(v, op('sub', 0, 'vfvd')))
        add = _and(domain, _and(reverse, _and(op('pos', directed), moving)))
        mask = _mask(add, env, train.shape)
        fit, check = train & mask, valid & mask
        if int(fit.sum()) < support or not check.any() or np.any((fit | check) & ~y[:, j-1]):
            continue
        weak = abs(x) <= eps
        if mode == 'supported' and (int((fit & weak).sum()) < support or not (check & weak).any()):
            add = _and(add, _above(directed, eps))
        yield j, (add, 0, dict(info, fit=int(fit.sum()), check=int(check.sum()),
                               weak_fit=int((fit & weak).sum()), weak_check=int((check & weak).sum())))


def _weak_decay(env, train, valid, group, y, j, held, port, eps, support):
    """Estimate a lower continuation factor from same-window port increments."""
    i, u, g = f'ice{j}_prev', f'vce{j}_prev', f'G{j}'
    if any(k not in env for k in (i, i+'2', u, u+'2')):
        return
    domain = held if g not in env else _and(held, _not(op('pos', g)))
    increasing = _and(_above(op('abs', port), op('abs', port+'2')),
                      _above(op('abs', port+'2'), eps))
    growing = _and(increasing, op('pos', op('mul', port, port+'2')))
    small = _and(_above(i+'2', -eps), _and(_above(i, i+'2'), op('neg', i)))
    bound = op('sub', 0, 'vfvd')
    reverse = _and(_above(bound, u), _above(bound, u+'2'))
    event = _and(_and(domain, growing), _and(small, reverse))
    mask = _mask(event, env, y.shape)
    rows = _pairs(mask, train, group)
    if len(rows) < support:
        return
    x = env[port]
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        ratios = (x[rows+1]-x[rows]) / (x[rows]-env[port+'2'][rows])
    if not np.isfinite(ratios).all() or ratios.min() <= 0 or ratios.max() > 1:
        return
    factor = float(ratios.min())

    def forecast(z):
        return op('add', z, op('mul', factor, op('sub', z, z+'2')))

    veto = _and(event, _and(op('pos', forecast(i)), _above(forecast(u), bound)))
    test = _mask(veto, env, y.shape)
    fit, check = train & test, valid & test
    if not fit.any() or not check.any() or np.any((fit | check) & y):
        return
    yield 0, veto, dict(kind='weak_decay', factor=factor, pairs=len(rows),
                        fit_off=int(fit.sum()), check_off=int(check.sum()))


def _leakage(env, train, valid, y, j, gates, support, mode):
    gate, i, u = f'G{j}', f'ice{j}_prev', f'vce{j}_prev'
    if any(k not in env for k in (gate, gate+'_prev', i, i+'2', u)):
        return
    reference = train & (env[gate+'_prev'] == 0) & (env[u] > 0)
    if int(reference.sum()) < support:
        return
    with np.errstate(over='ignore'):
        slope = float(np.median(env[i][reference] / env[u][reference]))
    if not np.isfinite(slope) or slope <= 0:
        return
    context = _blocked(gates)
    mask = _mask(context, env, y.shape)
    fit, check = mask & train, mask & valid
    if int(fit.sum()) < support or not check.any():
        return
    if mode == 'both' and any(int((fit & z).sum()) < support or not (check & z).any() for z in (y, ~y)):
        return
    take = _above(op('mul', -slope, 'vfvd'), _limited_voltage(i))
    if np.any((fit | check) & (_mask(take, env, y.shape) != y)):
        return
    yield _and(context, take), _and(context, _not(take)), dict(
        kind='leakage', mode=mode, conductance=slope, reference=int(reference.sum()),
        fit_on=int((fit & y).sum()), fit_off=int((fit & ~y).sum()),
        check_on=int((check & y).sum()), check_off=int((check & ~y).sum()))


def _rebalance(expr):
    """Reduce Boolean chain depth without changing the order of any arithmetic."""
    if not isinstance(expr, (list, tuple)):
        return expr
    name, *parts = expr
    if name not in ('and', 'or'):
        return expr
    leaves = []
    while parts:
        node = parts.pop()
        if isinstance(node, (tuple, list)) and node[0] == name:
            parts.extend(node[1:])
        else:
            node = _rebalance(node)
            leaves.append((depth(node), node))
    while len(leaves) > 1:
        leaves.sort(key=lambda pair: pair[0], reverse=True)
        _, a = leaves.pop()
        height, b = leaves.pop()
        leaves.append((height+1, op(name, a, b)))
    return leaves[0][1]


def response_x(expressions, env, y, group, train, valid, *, edge, loop, leakage,
               rails, eps_i, support, event_support, max_depth, weak=False, rebalance=False, opened=False,
               open_mode='base', path_response='off', series_trial='off'):
    """Fit on training windows. Accept only exact proposals within the depth budget."""
    validate_response(edge, loop, leakage, weak, rebalance, opened, open_mode, path_response, series_trial)
    out = list(expressions)
    logs = [[] for _ in out]
    gates = [k for k in env if re.fullmatch(r'G[1-9]\d*', k)]
    if not gates or 'vfvd' not in env:
        return out, logs
    ports = [k for k in env if re.fullmatch(r'io\d*_prev', k)]
    port = ports[0] if len(ports) == 1 and ports[0]+'2' in env and eps_i > 0 else None
    held = _held_domain(env)
    loops = {}
    if port and held is not None and loop != 'off':
        loops = dict(_loops(env, train, valid, y, held, port, eps_i, support, loop))
    paths = {}
    if opened and port and held is not None and rails:
        from .open_path import open_paths
        for k, test in open_paths(env, train, valid, group, y, held, port, rails, eps_i, support,
                                  mode=open_mode):
            paths.setdefault(k, []).append(test)
    if path_response != 'off' and port and rails:
        from .path_response import path_responses
        for k, test in path_responses(env, train, valid, group, y, port, rails, eps_i,
                                      support, path_response):
            paths.setdefault(k, []).append(test)
    if series_trial != 'off' and rails:
        from .series_trial import series_trials
        for k, test in series_trials(env, train, valid, group, y, rails, eps_i, support, series_trial):
            paths.setdefault(k, []).append(test)
    for j, original in enumerate(expressions, 1):
        active = y[:, j-1]
        tests = list(paths.get(j, []))
        if j in loops:
            tests.append(loops[j])
        if port and held is not None and weak:
            tests.extend(_weak_decay(env, train, valid, group, active, j, held, port, eps_i, support))
        if leakage != 'off':
            tests.extend(_leakage(env, train, valid, active, j, gates, support, leakage))
        if port and edge != 'off':
            tests.extend(_edge(env, group, train, valid, active, j, port, rails, eps_i, event_support, edge))
        if not tests:
            continue
        # Competing simultaneously triggered edges must agree.
        no_add = _blocked([a for a, _, _ in tests])
        no_veto = _blocked([b for _, b, _ in tests])
        yes, no = _and(_not(no_add), no_veto), _and(no_add, _not(no_veto))
        candidate = op('or', yes, _and(original, _not(no)))
        initial_depth = depth(candidate)
        if rebalance and initial_depth > max_depth:
            candidate = _rebalance(candidate)
        if depth(candidate) > max_depth:
            continue
        wrong = _mask(original, env, active.shape) != active
        after = _mask(candidate, env, active.shape) != active
        if np.any((train | valid) & ~wrong & after):
            continue
        out[j-1] = candidate
        logs[j-1].append(dict(kind='port_response', initial_depth=initial_depth,
                              final_depth=depth(candidate), tests=[z for _, _, z in tests],
                              fit_gain=int((train & wrong & ~after).sum()),
                              validation_gain=int((valid & wrong & ~after).sum())))
    return out, logs
