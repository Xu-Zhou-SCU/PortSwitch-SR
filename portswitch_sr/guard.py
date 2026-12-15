"""Optional X-only refinement with explicit protection of already correct labels."""
import re
import numpy as np

from .physics import cost, depth, evaluate, op
from .refine import _contexts, _cut, _signals


def _mask(expr, env, size):
    return np.broadcast_to(evaluate(expr, env), size) > .5


def _blocked(gates):
    # Balanced tree keeps the depth logarithmic for larger converters.
    nodes = [op('pos', g) for g in gates]
    while len(nodes) > 1:
        nodes = [op('or', nodes[i], nodes[i+1]) if i+1 < len(nodes) else nodes[i]
                 for i in range(0, len(nodes), 2)]
    return op('not', nodes[0])


def _conditional(expr, channel, env, y, train, valid, max_depth, eps_u, limited=False):
    """Compare local evidence on gate-blocked rows. A blocked gate alone says nothing about X."""
    gates = [name for name in env if re.fullmatch(r'G[1-9]\d*', name)]
    if not gates or 'vfvd' not in env:
        return expr, None
    blocked = _blocked(gates)
    domain = _mask(blocked, env, y.shape)
    fit, check = domain & train, domain & valid
    if fit.sum() < 2 or not check.any():
        return expr, None
    u, i = f'vce{channel}_prev', f'ice{channel}_prev'
    bound = op('add', 'vfvd', eps_u) if eps_u else 'vfvd'
    # Preserve the forward-drop comparison even when vfvd=0 makes it
    # indistinguishable from other polarities on this training trajectory.
    physical = op('gt', op('sub', 0, u), bound)
    bank = [physical, op('neg', i), op('neg', u), op('not', op('pos', i)), 0, 1]
    preferred = physical
    if limited and u+'2' in env:
        # Suppress extrapolation across a jump larger than the latest magnitude.
        delta = op('sub', u, u+'2')
        stable = op('not', op('gt', op('abs', delta), op('abs', u)))
        estimate = op('add', u, op('mul', stable, delta))
        preferred = op('gt', op('sub', 0, estimate), bound)
        bank.insert(0, preferred)
    wrong = _mask(expr, env, y.shape) != y
    candidates = []
    for atom in bank:
        miss = _mask(atom, env, y.shape) != y
        if np.any(fit & ~wrong & miss):
            continue
        rule = op('or', op('and', blocked, atom), op('and', op('not', blocked), expr))
        if depth(rule) > max_depth:
            continue
        gain = int(np.count_nonzero(fit & wrong & ~miss))
        if gain or atom in (physical, preferred):
            candidates.append(((-gain, atom != preferred, atom != physical, cost(atom)), rule, atom, miss))
    if not candidates:
        return expr, None
    rank, rule, atom, miss = min(candidates, key=lambda c:c[0])
    if np.any(check & ~wrong & miss):
        return expr, None
    return rule, dict(kind='blocked', predicate=atom, fit_gain=-rank[0],
                      validation_gain=int(np.count_nonzero(check & wrong & ~miss)))


def _tails(x, good, bad, support):
    """Yield one-sided cuts separating errors from every protected fit row."""
    keep = x[good]
    fix = x[bad]
    if len(fix) < support or not len(keep):
        return
    for upper in (False, True):
        bound = float(keep.min() if upper else keep.max())
        hit = fix[fix < bound] if upper else fix[fix > bound]
        if len(hit) < support:
            continue
        lo, hi = (float(hit.max()), bound) if upper else (bound, float(hit.min()))
        margin = (hi-lo)/max(abs(lo), abs(hi), 1e-300)
        yield len(hit), margin, upper, _cut(lo, hi)


def _refine(expr, env, y, train, valid, steps, support, max_depth):
    """Fit thresholds on the fit mask, veto regressions on internal validation."""
    records = []
    for _ in range(steps):
        pred = _mask(expr, env, y.shape)
        wrong = pred != y
        if np.count_nonzero(wrong & train) < support:
            break
        best = None
        for edge in _contexts(env):
            context = train if edge is None else train & _mask(edge, env, y.shape)
            for grow in (True, False):
                eligible = context & (pred != grow)
                bad = eligible & wrong
                if np.count_nonzero(bad) < support:
                    continue
                good = eligible & ~wrong
                if not good.any():
                    continue
                rows = np.flatnonzero(eligible)
                local = {k:v[rows] for k,v in env.items()}
                for signal in dict.fromkeys([*_signals(env), *_signals(env, True)]):
                    x = evaluate(signal, local)
                    if not np.isfinite(x).all():
                        continue
                    for gain, margin, upper, cut in _tails(x, good[rows], bad[rows], support):
                        clause = op('gt', signal, cut)
                        if upper:
                            clause = op('not', clause)
                        if edge is not None:
                            clause = op('and', edge, clause)
                        rule = (op('or', expr, clause) if grow
                                else op('and', expr, op('not', clause)))
                        rank = (-gain, -margin, cost(clause))
                        if depth(rule) <= max_depth and (best is None or rank < best[0]):
                            best = rank, rule, clause
        if best is None:
            break
        rank, rule, clause = best
        miss = _mask(rule, env, y.shape) != y
        if np.any((train | valid) & ~wrong & miss):
            break
        records.append(dict(kind='tail', predicate=clause, fit_gain=-rank[0],
                            validation_gain=int(np.count_nonzero(valid & wrong & ~miss))))
        expr = rule
    return expr, records


def guard_x(expr, channel, env, y, train, valid, *, blocked, steps, support, max_depth, eps_u, limited=False):
    """No changes to S-path classification, and no group identifiers as features."""
    records = []
    if blocked:
        expr, result = _conditional(expr, channel, env, y, train, valid, max_depth, eps_u, limited)
        if result is not None:
            records.append(result)
    expr, tails = _refine(expr, env, y, train, valid, steps, support, max_depth)
    return expr, records + tails
