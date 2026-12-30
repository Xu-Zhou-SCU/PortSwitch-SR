"""Causal reconstruction of a split-bus port from its voltage and current duals."""
from itertools import permutations

import numpy as np

from .mirror import reversal


def _geometry(network, flip, mode):
    """Identify an internal voltage difference and its reversal, plus current weights."""
    if mode not in ('path', 'bounded', 'dual', 'signed'):
        raise ValueError("Unknown port observer")
    n, h, w, alpha = (np.asarray(network[k]) for k in ('N', 'H', 'w', 'alpha'))
    if len(n) != len(flip) or not np.isfinite(w @ w) or not w @ w > 0:
        raise ValueError("Invalid port current dual")
    a = np.column_stack((h.T, n))
    target = np.r_[alpha, w]
    edges = {(j, k) for j, k in permutations(range(len(n)), 2)
             if np.max(abs(a[j] - a[k] - target)) < 1e-8}
    if not edges:
        raise ValueError("No two-branch internal voltage path")
    j, k = min(edges)
    if edges != {(j, k), (int(flip[k]), int(flip[j]))}:
        raise ValueError("Need a unique mirror orbit of internal voltage paths")
    coeff = -(n @ w)/(w @ w)
    if not np.allclose(coeff, -coeff[flip], rtol=0., atol=1e-8):
        raise ValueError("Port current dual is not antisymmetric")
    weights = [[i, int(f), float((coeff[i]-coeff[f])*.5)]
               for i, f in enumerate(flip) if i < f]
    return dict(mode=mode, pair=[j, k], weights=weights)


def attach(model, mode='signed'):
    """Derive a new observer from an independently fitted mirrored port model."""
    if model['schema'] not in ('port-law-v2', 'port-law-v3') or 'balance' in model:
        raise ValueError("Expected a fitted, unmodified split-bus model")
    flip = reversal(model['names'], model['channels'], model['symmetries'])[2]
    cfg = _geometry(model['network'], flip, mode)
    return dict(model, schema='port-law-v4', balance=cfg)


def checked(model, flip):
    cfg = model['balance']
    canonical = _geometry(model['network'], flip, cfg['mode'])
    # BLAS reductions can differ by a few ulps across machines. Validate
    # indices exactly and keep the frozen coefficients for both runtimes.
    expected = canonical['weights']
    actual = cfg['weights']
    if (dict(cfg, weights=expected) != canonical or len(actual) != len(expected)
            or any(len(row) != 3 or row[:2] != ref[:2]
                   or not np.isclose(row[2], ref[2], rtol=8*np.finfo(float).eps,
                                     atol=8*np.finfo(float).eps)
                   for row, ref in zip(actual, expected))):
        raise ValueError("Observer does not match the port network")
    canonical['weights'] = [[j, k, float(row[2])] for (j, k, _), row in zip(expected, actual)]
    return canonical


def observe(model, x, rails, v, i, flip, *, resolve_inputs=None, rail_offset=None):
    """Choose the lower cancellation path, pooling ties without a direction bias."""
    cfg = checked(model, flip)
    j, k = cfg['pair']
    f, g = flip[k], flip[j]
    u1, u2 = v[:, j]-v[:, k], v[:, f]-v[:, g]
    a, b = abs(v[:, j])+abs(v[:, k]), abs(v[:, f])+abs(v[:, g])
    u = np.where(a < b, u1, np.where(a > b, u2, .5*(u1+u2)))
    if cfg['mode'] == 'path':
        return i, u, None, None

    # Bound the voltage adjustment using only loop disagreement observed so far.
    p, n = rails.T
    maximum, minimum = np.maximum(u1, u2), np.minimum(u1, u2)
    amplitude = np.maximum(a, b)
    for supply, order, sign in ((p, np.arange(len(flip)), 1.), (n, flip, -1.)):
        total = np.zeros(len(v))
        cost = abs(supply)
        for ch in model['network']['path']:
            column = v[:, order[ch]]
            total += column
            cost += abs(column)
        value = sign*(supply-total)
        maximum = np.maximum(maximum, value)
        minimum = np.minimum(minimum, value)
        amplitude = np.maximum(amplitude, cost)
    spread = np.divide(maximum-minimum, amplitude, out=np.zeros_like(u), where=amplitude > 0)
    rho = np.maximum.accumulate(spread)
    radius = rho*(2*np.minimum(a, b) + rho*(abs(p)+abs(n)))
    if cfg['mode'] == 'bounded':
        return i, u, radius, None

    names = model['names']
    branch = x[:, [names.index(f'ice{q+1}_prev') for q in range(len(flip))]]
    dual = np.zeros_like(i)
    for j, k, weight in cfg['weights']:
        dual += weight*(branch[:, j]-branch[:, k])
    if resolve_inputs is not None:
        from .port_resolution import resolve
        vf, last = resolve_inputs
        return resolve(model, rails, v, i, vf, last, flip, branch, dual, rho, u, radius,
                       rail_offset=rail_offset)
    return .5*(i+dual), u, radius, branch if cfg['mode'] == 'signed' else None


def prior_signs(v, branch, flip, gates, last, vf, i, *, allow_current=False):
    """Preserve one-sided limits only in the zero-drop, held-gate sign classifier.

    Both voltage zeros must agree with their respective current signs.
    An opt-in observer also accepts a pair of nonzero branch currents.
    """
    active = ((i == 0) | allow_current) & (vf == 0) & (gates == last).all(axis=1)
    if not active.any():
        return v
    voltage, current = v[active], branch[active]
    neg = np.signbit(voltage)
    supported = (current == 0) & (i[active, None] == 0)
    if allow_current:
        supported |= (current != 0) & (current[:, flip] != 0)
    valid = ((voltage == 0) & supported & (gates[active] == 1)
             & (neg == np.signbit(current)))
    paired = valid & valid[:, flip] & (neg != neg[:, flip])
    prior = v.copy()
    prior[active] = np.where(paired, np.copysign(1., voltage), voltage)
    return prior
