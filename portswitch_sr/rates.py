"""Optional comparisons between two completed electrical histories."""
import re

from .physics import op


def validate_rates(mode, symmetries):
    if mode not in ('off', 'local', 'paired'):
        raise ValueError("relative_rates must be off, local or paired")
    if mode == 'paired' and not symmetries:
        raise ValueError("Paired rates need a role permutation")


def rate_atoms(names, orders, mode):
    """Produce division-free tests. A tie makes both strict comparisons false.

    Local tests compare a one-step increment with the last magnitude.
    Paired tests compare relative changes over a common time interval.
    The common step cancels in a rate ordering. This does not approximate
    missing gate edges or guarantee invariance to resampling.
    """
    validate_rates(mode, orders)
    if mode == 'off':
        return
    available = set(names)

    def magnitude(x):
        return op('abs', x)

    def increment(x):
        return magnitude(op('sub', x, x+'2'))

    if mode == 'local':
        for key in names:
            if not re.fullmatch(r'(?:vce[1-9]\d*|ice[1-9]\d*|io\d*)_prev', key):
                continue
            if key+'2' in available:
                yield op('gt', increment(key), magnitude(key))
                yield op('gt', increment(key), op('mul', .5, magnitude(key)))
        return

    seen = set()
    for order in orders:
        for j, k in enumerate(order, 1):
            pair = tuple(sorted((j, k)))
            if j == k or pair in seen:
                continue
            seen.add(pair)
            for kind in ('ice', 'vce'):
                a, b = (f'{kind}{i}_prev' for i in pair)
                if not {a, b, a+'2', b+'2'} <= available:
                    continue
                # |da/a| > |db/b| after clearing denominators. At zero
                # the product comparison itself defines the result.
                left = op('mul', increment(a), magnitude(b))
                right = op('mul', increment(b), magnitude(a))
                yield op('gt', left, right)
                yield op('gt', right, left)
