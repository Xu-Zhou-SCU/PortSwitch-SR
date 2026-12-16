"""Cross-check scaled port-current terms using a redundant KCL measurement."""
from itertools import combinations, product
import re

import numpy as np

from .guard import _mask
from .physics import depth, freeze, op
from .response import _rebalance


def _balanced(env, port, terms, rows):
    # A physical identity has to hold for both lags, including weak currents.
    for suffix in ('', '2'):
        target = env[port+suffix][rows]
        total = sum(s*env[k+suffix][rows] for k, s in terms)
        error = np.max(abs(total-target))
        scale = np.max(abs(target))
        if not scale or not error <= 128*np.finfo(float).eps*scale:
            return False
    return True


def _identify(env, port, train, valid, eps, support):
    loaded = abs(env[port]) > eps
    if int((train & loaded).sum()) < support or not (valid & loaded).any():
        return
    names = sorted(k for k in env if re.fullmatch(r'ice\d+_prev', k) and k+'2' in env)
    # Prefer the shortest signed sum. Resolve equivalent series branches by
    # name order on the fit window, without searching on validation rows.
    for size in (2, 3):
        for keys in combinations(names, size):
            for signs in product((1, -1), repeat=size):
                terms = tuple(zip(keys, signs))
                if _balanced(env, port, terms, train):
                    return terms if _balanced(env, port, terms, valid) else None


def _conductances(env, terms, train, valid, eps, support):
    """Estimate the forward conducting law. Leave other branches measured."""
    slopes = {}
    for name, _ in terms:
        voltage = 'vce'+name[3:]
        if voltage not in env or voltage+'2' not in env:
            continue
        current = env[name]
        ref = train & (current > eps)
        if int(ref.sum()) < support or not (valid & (current > eps)).any():
            continue
        drop = env[voltage][ref]-env['vfvd'][ref]
        if not np.all(drop > 0):
            continue
        with np.errstate(over='ignore'):
            slope = float(np.median(current[ref]/drop))
        if not 0 < slope < np.inf:
            continue
        for suffix in ('', '2'):
            i = env[name+suffix]
            rows = (train | valid) & (i > eps)
            estimate = slope*(env[voltage+suffix][rows]-env['vfvd'][rows])
            if not np.all(abs(estimate-i[rows]) <= eps):
                break
        else:
            slopes[name] = slope
    return slopes


def _current(terms, slopes, suffix, eps):
    total = None
    for name, sign in terms:
        i = name+suffix
        branch = i
        if name in slopes:
            voltage = 'vce'+i[3:]
            estimate = op('mul', slopes[name], op('sub', voltage, 'vfvd'))
            delta = op('sub', estimate, i)
            # The estimate must be closer to the measurement than zero is.
            use = op('and', op('gt', i, eps), op('gt', i, op('abs', delta)))
            branch = op('add', i, op('mul', use, delta))
        if total is None and sign > 0:
            total = branch
        else:
            total = op('add' if sign > 0 else 'sub', total or 0, branch)
    return total


def _rewrite(node, port, history):
    """Preserve direct measurements, including polarity and loading checks."""
    if not isinstance(node, tuple):
        return node
    name, *args = node
    if name == 'mul' and isinstance(args[0], (int, float)) and abs(args[0]) not in (0, 1):
        if args[1] == port:
            return op(name, args[0], history[0])
        if args[1] == op('sub', port, port+'2'):
            return op(name, args[0], op('sub', *history))
    return op(name, *(_rewrite(x, port, history) for x in args))


def reconstruct(expressions, env, y, group, train, valid, rails, eps, support, max_depth):
    """Require the measured and reconstructed expressions to agree on ON.

    The optional check can only veto an ON prediction. An erroneous new veto
    on either fitting or validation rows disqualifies the whole channel edit.
    All histories are measured at the same row, with no temporal pairing.
    """
    out = list(expressions)
    logs = [[] for _ in out]
    ports = [k for k in env if re.fullmatch(r'io\d*_prev', k)]
    if len(ports) != 1 or ports[0]+'2' not in env or 'vfvd' not in env or eps <= 0:
        return out, logs
    port = ports[0]
    terms = _identify(env, port, train, valid, eps, support)
    if not terms:
        return out, logs
    slopes = _conductances(env, terms, train, valid, eps, support)
    if not slopes:
        return out, logs
    history = tuple(_current(terms, slopes, s, eps) for s in ('', '2'))
    for j, original in enumerate(expressions):
        expr = freeze(original)
        check = _rewrite(expr, port, history)
        if check == expr:
            continue
        candidate = op('and', expr, check)
        initial = depth(candidate)
        if initial > max_depth:
            candidate = _rebalance(candidate)
        if depth(candidate) > max_depth:
            continue
        active = y[:, j]
        wrong = _mask(expr, env, active.shape) != active
        after = _mask(candidate, env, active.shape) != active
        if np.any((train | valid) & ~wrong & after):
            continue
        out[j] = candidate
        logs[j].append(dict(kind='reconstruction', port=port, kcl=terms,
                            conductance=slopes, initial_depth=initial, final_depth=depth(candidate),
                            fit_gain=int((train & wrong & ~after).sum()),
                            validation_gain=int((valid & wrong & ~after).sum())))
    return out, logs
