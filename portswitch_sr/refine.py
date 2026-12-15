"""Optional calibration of continuous comparisons after Boolean rule search."""
import numpy as np

from .physics import cost, depth, evaluate, op


def _cut(lo, hi):
    # The lower sample must fail strict > and the upper sample must pass.
    mid = float(lo / 2 + hi / 2)
    return mid if lo <= mid < hi else float(lo)


def _best_window(x, rewards):
    """Maximize signed gain on a sorted vector. Never break ties between samples."""
    ends = np.r_[np.flatnonzero(x[1:] != x[:-1]), len(x)-1]
    prefix = np.r_[0, np.cumsum(rewards, dtype=np.int64)[ends]]
    gains = prefix[1:] - np.minimum.accumulate(prefix[:-1])
    j = int(gains.argmax())
    i = int(prefix[:j+1].argmin())
    left = None if i == 0 else _cut(x[ends[i-1]], x[ends[i-1]+1])
    right = None if j == len(ends)-1 else _cut(x[ends[j]], x[ends[j]+1])
    return int(gains[j]), left, right


def _predicate(signal, left, right):
    lower = op('gt', signal, left) if left is not None else None
    upper = op('not', op('gt', signal, right)) if right is not None else None
    if lower and upper:
        return op('and', lower, upper)
    return lower or upper or 1


def _signals(env, voltage_margin=False):
    for name in env:
        if not name.startswith(('ice', 'io', 'vce')) or not name.endswith('_prev'):
            continue
        signal = name
        if voltage_margin and name.startswith('vce') and 'vfvd' in env:
            # Keep the original orientation. Subtract the forward drop in
            # the observed direction and preserve exact zero at the origin.
            sign = op('sub', op('pos', name), op('neg', name))
            signal = op('sub', name, op('mul', sign, 'vfvd'))
        yield signal
        if name+'2' in env:
            delta = op('sub', name, name+'2')
            yield delta
            yield op('add', signal, delta)


def _contexts(env):
    """The unconditional domain and both edge directions of every available gate."""
    yield None
    for name in env:
        if name.startswith('G') and name[1:].isdigit() and name+'_prev' in env:
            now = op('pos', name)
            old = op('pos', name+'_prev')
            yield op('and', now, op('not', old))
            yield op('and', old, op('not', now))


def refine_windows(seed, env, rows, target, steps, max_depth, min_gain=4,
                   voltage_margin=False, regression_cost=1):
    """Learn additions and vetoes on fit rows only, with unit misclassification loss."""
    if not len(rows):
        return
    local = {name: values[rows] for name, values in env.items()}
    y = target[rows].astype(bool)
    current = np.broadcast_to(evaluate(seed, local), y.shape) > .5
    ordered = []
    expr = seed
    for _ in range(steps):
        if np.count_nonzero(current != y) < min_gain:
            return
        if not ordered:
            for signal in _signals(local, voltage_margin):
                x = evaluate(signal, local)
                if not np.isfinite(x).all() or np.min(x) == np.max(x):
                    continue
                idx = np.argsort(x)
                ordered.append((signal, x[idx], idx))
        best = None
        for grow in (True, False):
            active = current != grow
            if np.count_nonzero(active & (y == grow)) < min_gain:
                continue
            rewards = np.where(y == grow, 1, -regression_cost)
            for edge in _contexts(local):
                domain = active if edge is None else active & (evaluate(edge, local) > .5)
                possible = np.count_nonzero(domain & (y == grow))
                if possible < min_gain or (best and possible < -best[0][0]):
                    continue
                for signal, values, idx in ordered:
                    keep = domain[idx]
                    gain, lo, hi = _best_window(values[keep], rewards[idx[keep]])
                    if gain < min_gain:
                        continue
                    clause = _predicate(signal, lo, hi)
                    if edge is not None:
                        clause = edge if clause == 1 else op('and', edge, clause)
                    rule = (op('or', expr, clause) if grow
                            else op('and', expr, op('not', clause)))
                    rank = (-gain, cost(rule))
                    if (best is None or rank < best[0]) and depth(rule) <= max_depth:
                        best = rank, rule
        if best is None:
            return
        _, expr = best
        current = evaluate(expr, local) > .5
        yield expr
