"""Propose conduction rules using voltage/current directions on signed ports."""
from functools import reduce

from .physics import op


def validate_direction(mode, pool, transforms):
    if mode not in ('off', 'flow', 'contrast'):
        raise ValueError('Expected port_direction off, flow or contrast')
    if mode != 'off' and (pool != 'compact' or not transforms):
        raise ValueError('port_direction needs the compact role pool and permutations')


def voltage_signs(info, line, lag):
    """Return strict +/- predicates. Ignore ties, abstain on disagreement."""
    pairs = info['pairs'][line]
    if not pairs or lag not in ('_prev', '_prev2'):
        raise ValueError('Expected inferred voltage pairs and a completed history')
    voltage = info['voltage']
    votes = [op('gt', voltage[a]+lag, voltage[b]+lag) for a, b, _ in pairs]
    opposite = [op('gt', e[2], e[1]) for e in votes]
    if len(votes) == 1:
        return votes[0], opposite[0]
    high, low = (reduce(lambda x, y: op('or', x, y), seq) for seq in (votes, opposite))
    return op('and', high, op('not', low)), op('and', low, op('not', high))


def _relations(x, y):
    # Under simultaneous polarity reversal both predicates are unchanged.
    for a, b in (y, y[::-1]):
        yield op('or', op('and', x[0], a), op('and', x[1], b))


def direction_atoms(info):
    """Use sign comparisons only, including when a port has scale 1/2."""
    for line in info['lines']:
        history = []
        for lag in ('_prev', '_prev2'):
            u = voltage_signs(info, line, lag)
            i = op('pos', line+lag), op('neg', line+lag)
            yield from u
            yield from _relations(u, i)
            history.append((u, i))
        (u, i), (old_u, old_i) = history
        for other in (old_u, old_i):
            yield from _relations(u, other)
        yield from _relations(old_u, i)
        yield from _relations(i, old_i)
        yield op('and', u[0], old_u[1])
        yield op('and', u[1], old_u[0])
