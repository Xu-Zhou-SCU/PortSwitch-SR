"""Optional gate-edge search using a declared pair of split-link voltages."""
import math
import re
import numpy as np

from .physics import op, evaluate, depth
from .refine import _contexts, _cut
from .guard import _blocked, _mask


def validate_rails(names, rails, span):
    if type(span) is not int or span < 1:
        raise ValueError("x_span must be a positive integer")
    if rails is None:
        return
    if (not isinstance(rails, (tuple, list)) or len(rails) != 2 or rails[0] == rails[1]
            or not all(isinstance(k, str) and k in names and
                       re.fullmatch(r'[UuVv][A-Za-z0-9_]*_prev', k) for k in rails)):
        raise ValueError("x_rails must name two distinct previous voltage columns")
    if not any(re.fullmatch(r'io\d*_prev', k) for k in names):
        raise ValueError("x_rails requires an output current history")


def _separator(voltage, delta, labels, span):
    """Largest geometric margin over both polarities and bounded integer slopes."""
    best = None
    for k in range(-span, span+1):
        z = voltage + k*delta
        if not np.isfinite(z).all():
            continue
        on, off = z[labels], z[~labels]
        for positive, lo, hi in ((True, off.max(), on.min()), (False, on.max(), off.min())):
            if lo >= hi:
                continue
            margin = float(hi-lo)/math.hypot(1, k)
            rank = (-margin, abs(k), k)
            if best is None or rank < best[0]:
                best = rank, k, positive, _cut(lo, hi)
    return best


def balance_edges(expr, channel, env, y, train, valid, *, rails, span, support, eps_i, max_depth):
    """Fit thresholds only on inner fit rows. Veto all imperfect validation edges."""
    ports = [name for name in env if re.fullmatch(r'io\d*_prev', name)]
    gates = [name for name in env if re.fullmatch(r'G[1-9]\d*', name)]
    if not gates:
        return expr, []
    active = op('not', _blocked(gates))
    current = op('not', _blocked([op('gt', op('abs', k), eps_i) for k in ports]))
    domain = op('and', active, current)
    signal = f'vce{channel}_prev'
    imbalance = op('sub', *rails)
    delta = evaluate(imbalance, env)
    seen, edits = set(), []
    for edge in _contexts(env):
        if edge is None:
            continue
        context = op('and', domain, edge)
        eligible = _mask(context, env, y.shape)
        fit, check = train & eligible, valid & eligible
        signature = np.packbits(fit).tobytes()
        if signature in seen:
            continue
        seen.add(signature)
        labels = y[fit]
        if min(labels.sum(), (~labels).sum()) < support or not check.any():
            continue
        best = _separator(env[signal][fit], delta[fit], labels, span)
        if best is None:
            continue
        rank, k, positive, cut = best
        z = op('add', signal, op('mul', k, imbalance)) if k else signal
        split = op('gt', z, cut)
        if not positive:
            split = op('not', split)
        rule = op('or', op('and', context, split), op('and', op('not', context), expr))
        if depth(rule) > max_depth:
            continue
        if np.any((_mask(split, env, y.shape) != y) & (fit | check)):
            continue
        wrong = _mask(expr, env, y.shape) != y
        edits.append(dict(kind='balance', edge=edge, predicate=split, coefficient=k,
                          margin=-rank[0], fit_labels=int(fit.sum()), check_labels=int(check.sum()),
                          fit_gain=int((fit & wrong).sum()), validation_gain=int((check & wrong).sum())))
        expr = rule
    return expr, edits
