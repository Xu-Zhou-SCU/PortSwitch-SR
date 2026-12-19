"""Discover short signed port balances and offer oriented conduction predicates.

Only fitting rows of completed histories are used to identify balances.
A fitted relation is evidence of compatibility, not proof of a wiring diagram.
"""
from itertools import combinations, product
import re

import numpy as np

from .physics import op


def validate_share(mode, pool, transforms):
    if mode not in ('off', 'level', 'motion'):
        raise ValueError('Expected port_share off, level or motion')
    if mode != 'off' and (pool != 'compact' or not transforms):
        raise ValueError('port_share needs the compact role pool and permutations')


def _mapped(key, mapping):
    value = mapping.get(key, key)
    if isinstance(value, str):
        return value, 1
    if (isinstance(value, tuple) and len(value) == 3 and
            value[:2] == ('mul', -1.) and isinstance(value[2], str)):
        return value[2], -1
    raise ValueError('Expected a signed column permutation')


def _image(law, mapping):
    port, terms = law
    target, sign = _mapped(port, mapping)
    if _mapped(port+'2', mapping) != (target+'2', sign):
        raise ValueError('Inconsistent port history')
    parts = []
    for key, weight in terms:
        new, polarity = _mapped(key, mapping)
        if _mapped(key+'2', mapping) != (new+'2', polarity):
            raise ValueError('Inconsistent branch history')
        parts.append((new, weight*sign*polarity))
    return target, tuple(sorted(parts))


def _confirm(blocks, port, terms):
    for values in blocks:
        y = values[port]
        scale = np.max(np.abs(y))
        if scale == 0:
            return False
        total = np.zeros_like(y)
        for name, sign in terms:
            x = values[name]
            if np.count_nonzero(np.abs(x) > scale/256)*100 < len(y):
                return False
            total += sign*x
        if np.max(np.abs(y-total)) > scale/8192:
            return False
    return True


def balances(env, groups, train, mappings):
    """Search up to three branches per port. Retain complete signed orbits."""
    groups, train = np.asarray(groups), np.asarray(train)
    if (train.dtype.kind != 'b' or train.shape != groups.shape or groups.ndim != 1
            or not train.any() or not mappings):
        raise ValueError('Expected a nonempty fit mask, groups and permutations')
    ids = np.unique(groups)
    if len(np.unique(groups[train])) != len(ids):
        raise ValueError('Every group needs fitting rows')
    found = set()
    for kind, pattern in [('ice', r'io[0-9]*'), ('vce', r'(?:Udc[pn][0-9]+|udc)')]:
        keys = sorted(k for k in env if re.fullmatch(kind+r'[1-9]\d*_prev', k)
                      and k+'2' in env)
        ports = sorted(k for k in env if re.fullmatch(pattern+'_prev', k)
                       and k+'2' in env)
        if not ports or len(keys) < 2:
            continue
        if len(keys) > 12:
            raise ValueError('port_share supports at most twelve branch histories per quantity')
        blocks = []
        for group in ids:
            fit = (groups == group) & train
            for lag in ('', '2'):
                values = {k: np.asarray(env[k+lag], dtype=float)[fit] for k in keys+ports}
                if not all(np.isfinite(x).all() for x in values.values()):
                    raise ValueError('Nonfinite history')
                blocks.append(values)
        # A short screen can only reject candidates that would fail on a full block.
        # Recheck the exact maximum residual and support on every fitting row.
        with np.errstate(over='raise', invalid='raise'):
            for port in ports:
                first = blocks[0]
                limit = np.max(np.abs(first[port]))/8192
                thin = {k: v[:64] for k, v in first.items()}
                for n in (2, 3):
                    valid = set()
                    for names in combinations(keys, n):
                        for signs in product((-1, 1), repeat=n):
                            terms = tuple(zip(names, signs))
                            total = sum(s*thin[k] for k, s in terms)
                            if np.max(np.abs(thin[port]-total)) <= limit and _confirm(blocks, port, terms):
                                valid.add((port, terms))
                    if valid:
                        found.update(valid)
                        break
    while found:
        closed = {law for law in found if all(_image(law, m) in found for m in mappings)}
        if closed == found:
            break
        found = closed
    return sorted(found)


def share_atoms(laws, mode):
    """Test signed half-port contributions with a local roundoff margin.

    For p = a + b the sign of a - p/2 orders the two contributions.
    A three-term law compares one contribution with the remaining pair.
    Increment comparisons scale the margin before temporal cancellation.
    """
    if mode not in ('level', 'motion'):
        raise ValueError('Expected level or motion')
    for port, key, sign in sorted({(p, k, s) for p, terms in laws for k, s in terms}):
        def at(lag):
            a, b = key+lag, port+lag
            half = op('mul', .5*sign, b)
            scale = op('add', op('abs', a), op('abs', half))
            return op('sub', a, half), scale
        delta, scale = at('')
        items = [(delta, scale)]
        if mode == 'motion':
            old, before = at('2')
            items.append((op('sub', delta, old), op('add', scale, before)))
        for value, size in items:
            guard = op('mul', 2.**-9, size)
            yield op('gt', value, guard)
            yield op('gt', op('mul', -1., value), guard)
