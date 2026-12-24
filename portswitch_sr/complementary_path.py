"""Learn a shared direction for complementary commands in signed port coordinates."""
import re

import numpy as np

from .path_pairs import _involution
from .physics import depth, evaluate, op


def _fit_pair(data, env, pair, chosen, port, train, valid, eps, pooled, support, limit,
              *, prefer_partition=False):
    first, second = pair
    gates = [f'G{n}' for n in pair]
    if any(g not in env or g+'_prev' not in env for g in gates):
        return
    observations = []
    for suffix in ('', '_prev'):
        a, b = [env[g+suffix] > 0 for g in gates]
        if np.any((train | valid) & (a == b)):
            return
    for n, gate in zip(pair, gates):
        enabled = (env[gate] > 0) & (data.y[:, n-1] > 0)
        held = env[gate+'_prev'] > 0
        if not all((enabled & train & mask).any() for mask in (held, ~held)):
            return
        observations.append((enabled, held, data.y[:, n-1] == 2))
    # Pool the roles before testing support. A contiguous validation window
    # can contain transitions in one direction only.
    mask, held, target = [np.concatenate(x) for x in zip(*observations)]
    fit, check = [mask & np.tile(x, 2) for x in (train, valid)]
    if any(not (check & state).any() for state in (held, ~held)):
        return
    if any((fit & label).sum() < max(1, support) for label in (target, ~target)):
        return
    if any(not (fit & state & label).any()
           for state in (held, ~held) for label in (target, ~target)):
        return
    current = np.concatenate([env[port], -env[port]])
    candidates = []
    for reverse in (False, True):
        x = -current if reverse else current
        rising = fit & ~held
        if np.any((x[rising] > -eps) != target[rising]):
            continue
        cut = None
        if pooled:
            lo = float(x[fit & held & ~target].max())
            hi = float(x[fit & held & target].min())
            if not lo < hi:
                continue
            cut = .5*lo + .5*hi
            if not lo < cut < hi:
                continue
        candidates.append((reverse, cut))
    if len(candidates) != 1:
        return
    reverse, cut = candidates[0]
    history = [op('pos', g+'_prev') for g in gates]
    complementary = op('pos', op('abs', op('sub', *history)))
    result = {}
    gain = 0
    for i, (n, gate) in enumerate(zip(pair, gates)):
        key = (n-1, 'igbt')
        old = chosen[key]
        negative = reverse != bool(i)

        def threshold(value):
            return -value if negative else value

        def direction(value):
            return op('gt', value, port) if negative else op('gt', port, value)

        if pooled:
            boundary = op('where', history[i], threshold(cut), threshold(-eps))
            proposed = direction(boundary)
        else:
            proposed = op('where', history[i], old, direction(threshold(-eps)))
        allowed = op('and', complementary, op('not', op('pos', gates[1-i])))
        expr = op('where', allowed, proposed, old)
        if depth(expr) > limit:
            return
        enabled, was_on, truth = observations[i]
        scope = enabled & (train | valid)
        if not pooled:
            scope &= ~was_on
        if np.any(scope & ((evaluate(expr, env) > .5) != truth)):
            return
        gain += int(np.count_nonzero(scope & ((evaluate(old, env) > .5) != truth)))
        result[key] = expr
    # A single global threshold can separate both regimes on the training
    # trace by accident. Prefer the held-only midpoint even on an exact tie,
    # provided both regimes passed the support and validation checks above.
    if gain or (prefer_partition and pooled):
        return result, dict(channels=[first, second], port=port, reverse=reverse,
                            rise_cut=-eps, held_cut=cut, repaired=gain,
                            train_rise=int((fit & ~held).sum()), check_rise=int((check & ~held).sum()),
                            train_held=int((fit & held).sum()), check_held=int((check & held).sum()))


def complementary_paths(data, chosen, transforms, train, valid, eps, pooled, support, limit, reserved,
                        *, prefer_partition=False):
    """Leave conduction and any previously identified series pair intact."""
    from .search import permute

    changes, records = {}, []
    if not np.isfinite(eps) or eps <= 0:
        return changes, records
    env = dict(zip(data.names, data.X.T))
    ports = [p for p in env if re.fullmatch(r'io\d*_prev', p)]
    if len(ports) != 1:
        return changes, records
    port, = ports
    for spec in transforms:
        mapping, order = permute(data.names, spec, len(data.channels))
        if not _involution(data.names, mapping, order):
            continue
        if any(mapping.get(p) != ('mul', -1., p) for p in (port, port+'2')):
            continue
        for j, k in enumerate(order, 1):
            keys = [(n-1, 'igbt') for n in (j, k)]
            if j >= k or any(x not in chosen or x in reserved or x in changes for x in keys):
                continue
            proposal = _fit_pair(data, env, (j, k), chosen, port, train, valid,
                                 eps, pooled, support, limit, prefer_partition=prefer_partition)
            if proposal:
                rules, record = proposal
                changes.update(rules)
                records.append(record)
    return changes, records
