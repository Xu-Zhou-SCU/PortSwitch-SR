"""Optional continuation of an established path near a trial-voltage boundary."""
from functools import reduce

import numpy as np

from .guard import _mask
from .physics import depth, op


def release_factor(mode):
    """Return a dimensionless release threshold. The fitted ON law is unchanged."""
    if mode not in ('off', 'half', 'zero'):
        raise ValueError("Expected x_persistence to be off, half or zero")
    return {'off': 1., 'half': .5, 'zero': 0.}[mode]


def _path(env, j, forward, eps, factor):
    voltage, current = f'vce{j}_prev', f'ice{j}_prev'
    gate = f'G{j}'
    required = [voltage, current, voltage+'2', current+'2', 'vfvd']
    if any(key not in env for key in required):
        return
    if (gate in env) != (gate+'_prev' in env) or (forward and gate not in env):
        return

    def oriented(value):
        return value if forward else op('sub', 0, value)

    terms = []
    if gate in env:
        terms.append(op('not', op('pos', op('abs', op('sub', gate, gate+'_prev')))))
        if forward:
            terms.append(op('pos', gate))
    for lag in ('', '2'):
        terms.extend([op('gt', oriented(voltage+lag), 'vfvd'),
                      op('gt', oriented(current+lag), eps)])
    domain = reduce(lambda a, b: op('and', a, b), terms)
    trial = oriented(op('sub', op('mul', 2., voltage), voltage+'2'))
    margin = op('and', op('gt', trial, op('mul', factor, 'vfvd')),
                op('gt', 'vfvd', trial))
    return domain, op('and', domain, margin)


def persist(expressions, env, y, train, valid, eps, support, max_depth, mode):
    """Try local voltage extrapolation on stable, strongly conducting histories.

    This is an ON proposal for binary trees. The usual gated branch selector
    still chooses the path. Never accept an internally false ON proposal.
    """
    factor = release_factor(mode)
    out, logs = list(expressions), [[] for _ in expressions]
    if mode == 'off' or eps <= 0:
        return out, logs
    for j, expr in enumerate(expressions, 1):
        for forward in (False, True):
            path = _path(env, j, forward, eps, factor)
            if not path:
                continue
            domain, proposal = path
            active = _mask(domain, env, train.shape)
            if (active & train).sum() < support or not (active & valid).any():
                continue
            hit = _mask(proposal, env, train.shape)
            if np.any(hit & (train | valid) & ~y[:, j-1]):
                continue
            candidate = op('or', out[j-1], proposal)
            if depth(candidate) > max_depth:
                continue
            gain = hit & ~_mask(out[j-1], env, train.shape)
            logs[j-1].append(dict(kind='persistence', mode=mode, forward=forward,
                                  fit=int((train & active).sum()), check=int((valid & active).sum()),
                                  fit_hits=int((train & hit).sum()), check_hits=int((valid & hit).sum()),
                                  fit_gain=int((train & gain).sum()),
                                  validation_gain=int((valid & gain).sum())))
            out[j-1] = candidate
    return out, logs
