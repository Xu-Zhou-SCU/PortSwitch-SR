"""Search for a shared orientation on co-commanded, opposing series branches."""
import re

import numpy as np

from .path_pairs import _involution
from .physics import depth, evaluate, op


def _opposing(a, b):
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    return scale > 0 and np.allclose(a, -b, atol=1e-12*scale, rtol=1e-9)


def _path(j, k, port, rails, use_rails, reverse, slew=None):
    """Predict the forward member. All analog measurements precede the command."""
    def difference(prefix, lag):
        return op('sub', f'{prefix}{j}_prev{lag}', f'{prefix}{k}_prev{lag}')

    def direction(suffix):
        bit = op('signbit', port+suffix)
        return bit if reverse else op('not', bit)

    if slew is None:
        current = difference('ice', '')
        projected = op('add', current, op('sub', current, difference('ice', '2')))
        size = op('abs', projected)
        jump = op('gt', size, op('mul', 2., op('abs', current)))
        reliable = op('and', op('pos', size), op('not', jump))
        steady = op('where', reliable, op('pos', projected), direction(''))
    else:
        # A relative limit becomes unreliable as the current approaches zero.
        source, cap = slew
        if source == 'port':
            current, previous = port, port+'2'
        else:
            current, previous = difference('ice', ''), difference('ice', '2')
        delta = op('sub', current, previous)
        projected = op('add', current, delta)
        fallback = op('gt', op('abs', delta), cap)
        valid = op('and', op('not', fallback), op('pos', op('abs', projected)))
        if source == 'port':
            # Keep the measured sign (including -0) on an exact cancellation.
            bit = op('signbit', op('where', valid, projected, current))
            steady = bit if reverse else op('not', bit)
        else:
            steady = op('where', valid, op('pos', projected), direction(''))
    edge = direction('')
    if use_rails:
        # Distance to the midpoint versus distance to a nominal half-bus rail.
        offset = op('abs', difference('vce', ''))
        quarter = op('mul', .25, op('add', *sorted(rails)))
        edge = op('where', op('gt', offset, quarter), edge, direction('2'))
    held = op('and', op('pos', f'G{j}_prev'), op('pos', f'G{k}_prev'))
    return op('where', held, steady, edge)


def series_paths(data, chosen, transforms, train, valid, rails, mode, support, max_depth):
    """Require both path orientations in each split and exact internal agreement."""
    from .search import permute

    changes, records = {}, []
    use_rails = mode != 'series'
    env = dict(zip(data.names, data.X.T))
    if use_rails and (not rails or len(set(rails)) != 2 or len(rails) != 2
                      or any(r not in env or np.any(env[r] <= 0) for r in rails)):
        return changes, records
    for spec in transforms:
        mapping, order = permute(data.names, spec, len(data.channels))
        if not _involution(data.names, mapping, order):
            continue
        if use_rails and mapping.get(rails[0]) != rails[1]:
            continue
        ports = [p for p in env if re.fullmatch(r'io\d*_prev', p) and p+'2' in env
                 and all(mapping.get(q) == ('mul', -1., q) for q in (p, p+'2'))]
        if len(ports) != 1:
            continue
        for j, k in enumerate(order, 1):
            keys = ((j-1, 'igbt'), (k-1, 'igbt'))
            if j >= k or any(key not in chosen or key in changes for key in keys):
                continue
            names = ['G{}', 'G{}_prev', 'ice{}_prev', 'ice{}_prev2']
            if use_rails:
                names.append('vce{}_prev')
            if any(name.format(i) not in env for name in names for i in (j, k)):
                continue
            if any(not np.array_equal(env[t.format(j)] > 0, env[t.format(k)] > 0)
                   for t in names[:2]):
                continue
            if not all(_opposing(env[t.format(j)], env[t.format(k)]) for t in names[2:4]):
                continue
            left, right = data.y[:, j-1], data.y[:, k-1]
            domain = (train | valid) & (env[f'G{j}'] > 0) & ((left > 0) | (right > 0))
            if np.any(domain & (left+right != 3)):
                continue
            target = left == 2
            if any(np.count_nonzero(domain & subset & label) < count
                   for subset, count in ((train, max(1, support)), (valid, 1))
                   for label in (target, ~target)):
                continue
            held = env[f'G{j}_prev'] > 0
            if any(not (domain & train & mask).any() for mask in (held, ~held)):
                continue
            slew = None
            extra = {}
            if mode in ('series_port', 'series_branch'):
                source = mode.split('_')[1]
                fit = domain & train & held
                if np.count_nonzero(fit) < max(1, support):
                    continue
                if source == 'port':
                    delta = env[ports[0]][fit] - env[ports[0]+'2'][fit]
                else:
                    def paired(lag):
                        return env[f'ice{j}_prev{lag}'][fit] - env[f'ice{k}_prev{lag}'][fit]
                    delta = paired('') - paired('2')
                cap = float(np.median(np.abs(delta)))
                if not np.isfinite(cap) or cap <= 0:
                    continue
                slew = source, cap
                extra = dict(slew_source=source, slew_limit=cap, slew_samples=len(delta))
            candidates = []
            for reverse in (False, True):
                expr = _path(j, k, ports[0], rails, use_rails, reverse, slew)
                if np.all((evaluate(expr, env)[domain] > .5) == target[domain]):
                    candidates.append((expr, reverse))
            if len(candidates) != 1:
                continue
            expr, reverse = candidates[0]
            # Projection already checks the device's own gate. Retain the old
            # expression when the partner is disabled on an unseen command.
            pair = [op('where', op('pos', f'G{other}'), proposal, chosen[key])
                    for other, proposal, key in zip((k, j), (expr, op('not', expr)), keys)]
            if max(map(depth, pair)) > max_depth:
                continue
            changes.update(zip(keys, pair))
            records.append(dict(channels=[j, k], port=ports[0], reverse=reverse,
                                fit=int((domain & train).sum()), check=int((domain & valid).sum()),
                                held=int((domain & held).sum()), edge=int((domain & ~held).sum()),
                                **extra))
    return changes, records
