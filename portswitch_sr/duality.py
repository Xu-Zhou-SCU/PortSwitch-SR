"""Role exchange and directional comparisons for switching-rule discovery."""
import re

from .physics import op


def orient(mapping, names, reverse):
    """Flip the current reference of each declared source port, at all lags."""
    if (not isinstance(reverse, (list, tuple)) or
            not all(isinstance(k, str) and re.fullmatch(r'io\d*', k) for k in reverse)
            or len(set(reverse)) != len(reverse)):
        raise ValueError('reverse must list distinct current ports')
    for port in reverse:
        if port+'_prev' not in names:
            raise ValueError('Unknown reversed current port')
        for key in names:
            if key.startswith(port+'_prev'):
                # Multiplication, not zero minus the argument, preserves IEEE zero polarity.
                mapping[key] = op('mul', -1., mapping.get(key, key))
    return mapping


def paired_atoms(names, orders):
    """Generate both orientations of each role pair. No label or topology inputs."""
    seen = set()
    for order in orders:
        for j, k in enumerate(order, 1):
            if k == j or frozenset((j, k)) in seen:
                continue
            seen.add(frozenset((j, k)))
            a, b = f'G{j}', f'G{k}'
            if a in names and b in names:
                yield op('gt', a, b)
                yield op('gt', b, a)
            for kind in ('vce', 'ice'):
                a, b = f'{kind}{j}_prev', f'{kind}{k}_prev'
                if a not in names or b not in names:
                    continue
                yield op('gt', a, b)
                yield op('gt', b, a)
                yield op('gt', op('abs', a), op('abs', b))
                yield op('gt', op('abs', b), op('abs', a))
                if a+'2' in names and b+'2' in names:
                    difference = op('sub', a, b)
                    previous = op('sub', a+'2', b+'2')
                    estimate = op('add', difference, op('sub', difference, previous))
                    yield op('pos', estimate)
                    yield op('neg', estimate)
