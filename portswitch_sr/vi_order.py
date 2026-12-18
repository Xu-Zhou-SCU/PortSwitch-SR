"""Signed voltage-current comparisons for a shared conduction grammar."""
import re
from sys import float_info

from .physics import op


def validate_vi(mode, pool, symmetries):
    if mode not in ('off', 'temporal', 'exchange'):
        raise ValueError("Expected vi_order off, temporal or exchange")
    if mode != 'off' and (pool == 'off' or not symmetries):
        raise ValueError("vi_order requires a signed role pool")


def _directions(a, b, c, d):
    # Reject ties and weak differences of products, including on negative
    # branches. No divisions or assumed polarity of a current reference.
    p, q = op('mul', a, b), op('mul', c, d)
    delta = op('sub', p, q)
    tol = op('mul', 32*float_info.epsilon, op('add', op('abs', p), op('abs', q)))
    yield op('gt', delta, tol)
    yield op('gt', op('sub', q, p), tol)


def vi_atoms(names, orders, mode):
    """Order VI directions across two lags or two interchangeable roles."""
    validate_vi(mode, 'compact', orders)
    if mode == 'off':
        return
    available = set(names)
    ports = [k for k in names if re.fullmatch(r'io\d*_prev', k)]
    for j in sorted({i for order in orders for i in order}):
        v = f'vce{j}_prev'
        for i in [f'ice{j}_prev', *ports]:
            if {v, i, v+'2', i+'2'} <= available:
                yield from _directions(v, i+'2', v+'2', i)
    if mode == 'exchange':
        pairs = {tuple(sorted((j, k))) for order in orders
                 for j, k in enumerate(order, 1) if j != k}
        for j, k in sorted(pairs):
            v, w = f'vce{j}_prev', f'vce{k}_prev'
            a, b = f'ice{j}_prev', f'ice{k}_prev'
            if {v, w, a, b} <= available:
                yield from _directions(v, b, w, a)
