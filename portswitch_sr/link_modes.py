"""Voltage margins for a pair of interchangeable switch roles."""
from sys import float_info

from .physics import op


def validate_link(mode, pool, transforms):
    if mode not in ('off', 'link', 'advance'):
        raise ValueError('Expected link_modes off, link or advance')
    if mode != 'off' and (pool != 'compact' or not transforms):
        raise ValueError('link_modes needs the compact role pool and permutations')


def link_atoms(names, orders, rails, mode):
    """Enumerate even and odd voltage residuals at completed lags.

    Sum coordinates stay fixed under a swap. Difference coordinates change
    orientation when both the split rails and the device pair are exchanged.
    A two-cycle is required. Three-phase rotations still transform proposals.
    """
    validate_link(mode, 'compact', orders)
    if mode == 'off':
        return
    available = set(names)
    split = bool(rails)
    dc = list(rails) if split else ['udc_prev']
    if split and (len(dc) != 2 or dc[0] == dc[1]):
        raise ValueError('Expected two distinct rails')
    if not set(dc) <= available:
        return
    pairs = {(j, k) for order in orders for j, k in enumerate(order, 1)
             if j < k and order[k-1] == j}
    drop = op('abs', 'vfvd') if 'vfvd' in available else 0.
    for j, k in sorted(pairs):
        x, y = f'vce{j}_prev', f'vce{k}_prev'
        columns = [x, y, *dc]
        if not set(columns) <= available:
            continue

        def coordinates(lag):
            a, b = x+lag, y+lag
            total = op('add', dc[0]+lag, dc[1]+lag) if split else dc[0]+lag
            even, odd = op('add', a, b), op('sub', a, b)
            values = [op('sub', even, total), op('sub', even, op('mul', .5, total))]
            if split:
                delta = op('sub', dc[0]+lag, dc[1]+lag)
                values.extend([op('sub', odd, delta), op('add', odd, delta)])
            else:
                values.append(odd)
            return values

        signals = coordinates('')
        inputs = columns.copy()
        if mode == 'advance' and all(s+'2' in available for s in columns):
            inputs.extend(s+'2' for s in columns)
            projected = [op('add', u, op('sub', u, prev))
                         for u, prev in zip(signals, coordinates('2'))]
        else:
            projected = []
        # Use the magnitudes before cancellation for a symmetric guard.
        scale = op('add', op('abs', inputs[0]), op('abs', inputs[1]))
        for a in inputs[2:]:
            scale = op('add', scale, op('abs', a))
        limit = op('add', drop, op('mul', 32*float_info.epsilon, scale))
        for value in signals + projected:
            yield op('gt', value, limit)
            yield op('gt', op('mul', -1., value), limit)
