"""Conservative paired current evidence for signed binary16 development replay.

Fit using full precision. Supply measured histories rounded to nearest binary16
with signed zeros and subnormals intact. Use binary64 for evaluation. The bound
covers voltage storage error, conditional on the fitted current law and previous
states. A fitted turn-off maximum does not guarantee correct conduction.
"""

from fractions import Fraction
import math

import numpy as np

from examples.pair_support import protect
from examples.paired_current import _history, fit_current
from examples.release_margin import _rounded
from portswitch_sr.physics import op


def difference_limit(gain, limit, bound):
    """Fold the two half-cell radii and the fit residual into a strict cutoff.

    For |x| < B, a power of two B >= 2**-13, each binary16 cell has radius
    at most B / 4096. Differences are exact multiples of 2**-24 in binary64.
    Use the more conservative of exact arithmetic and the rounded replay test.
    """
    gain, limit, bound = map(float, (gain, limit, bound))
    if not (0 < gain < math.inf and 0 <= limit < math.inf
            and 2.**-13 <= bound <= 65536. and math.frexp(bound)[0] == .5):
        raise ValueError("Expected positive gain, nonnegative limit and binary power bound")
    residual = 3.e-12
    radius = bound / 2048.
    exact = (Fraction(limit) + Fraction(residual)) / Fraction(gain) + Fraction(radius)
    scale = 1 << 24
    high = 2 * 65504 * scale + 1
    low = min(math.floor(exact * scale), high - 1)
    # Floating multiplication and subtraction can round down to equality.
    while high - low > 1:
        mid = (low + high) // 2
        if gain * (mid / scale - radius) - residual > limit:
            high = mid
        else:
            low = mid
    return low / scale


def _pairs(names, width, rules):
    used = set()
    for rule in rules:
        roles = rule['roles']
        if len(roles) != 2:
            raise ValueError("Expected a pair")
        for role in roles:
            j, p, n = (role[k] for k in ('target', 'plus', 'minus'))
            if (any(type(k) is not int or not 0 <= k < width for k in (j, p, n))
                    or len({j, p, n}) != 3 or j in used):
                raise ValueError("Expected distinct branches and disjoint pairs")
            used.add(j)
            required = {f's{j+1}_prev', f'ice{j+1}_prev'}
            for k in (p, n):
                required.update((f'G{k+1}', f's{k+1}_prev', f'vce{k+1}_prev'))
            if f'G{j+1}' in names or not required.issubset(names):
                raise ValueError("Expected ungated target and gated neighbours with histories")
        yield tuple(sorted(e['target'] for e in roles))


def fit_bound(train, specs):
    """Add one common open range for both directions using only the fit trace."""
    specs = list(specs)
    if not specs:
        return []
    rules = fit_current(train, specs)
    env = dict(zip(train.names, train.X.T))
    list(_pairs(train.names, len(train.channels), rules))
    result = []
    for rule in rules:
        peak = 0.
        for e in rule['roles']:
            active, _, u, v = _history(env, e['target'], e['plus'], e['minus'])
            if not active.any():
                raise ValueError("Missing fit support")
            for voltage in (u, v):
                peak = max(peak, float(abs(_rounded(voltage[active])).max()))
        exponent = math.frexp(peak)[1] if peak else -13
        bound = 2.**max(-13, exponent)
        cutoff = difference_limit(rule['gain'], rule['limit'], bound)
        result.append(dict(rule, bound=bound, threshold=cutoff))
    return result


def _settings(rule):
    bound = rule['bound']
    threshold = difference_limit(rule['gain'], rule['limit'], bound)
    if threshold != rule['threshold']:
        raise ValueError("Inconsistent precomputed threshold")
    return float(bound), threshold


def bounded_holds(names, x, width, rules):
    """Validate replay inputs and return proposed holds before the veto."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("Expected distinct input names and aligned rows")
    env = dict(zip(names, x.T))
    out = np.zeros((len(x), width), dtype=bool)
    rules = list(rules)
    list(_pairs(names, width, rules))
    for rule in rules:
        bound, threshold = _settings(rule)
        for e in rule['roles']:
            j, p, n = (e[k] for k in ('target', 'plus', 'minus'))
            active, i, u, v = _history(env, j, p, n)
            if any(not np.isin(env[f's{k+1}_prev'], (0, 1, 2)).all() for k in (j, p, n)):
                raise ValueError("Invalid internal state history")
            if any(not np.array_equal(a, _rounded(a)) for a in (i, u, v)):
                raise ValueError("Expected finite signed binary16 histories")
            # A positive difference implies v > u, so two comparisons suffice.
            high = (u > -bound) & (v < bound) & (v - u > threshold)
            out[:, j] = active & (i == 0.) & np.signbit(i) & high
    return out


def apply_bound(names, x, previous, rules):
    """Return corrected states and veto mask. Previous means original outputs.

    Each row uses its supplied histories. For feedback, update the next row's
    history with the corrected output before calling the predictor again.
    """
    states = np.asarray(previous)
    if states.ndim != 2 or len(states) != len(x) or not np.isin(states, (0, 1, 2)).all():
        raise ValueError("Expected aligned internal states")
    rules = list(rules)
    width = states.shape[1]
    holds = bounded_holds(names, x, width, rules)
    proposal = np.where(holds & (states == 0), 1, states).astype(states.dtype)
    return protect(states, proposal, _pairs(names, width, rules))


def bounded_model(model, rules):
    """Return a diagnostic graph for validated binary16 inputs and ternary states.

    As with other exported graphs, the caller enforces the storage contract.
    Use bounded_holds to check input batches before running a scalar kernel.
    """
    outputs = list(model['rules'])
    rules = list(rules)
    list(_pairs(model['inputs'], len(outputs), rules))
    for rule in rules:
        bound, threshold = _settings(rule)
        proposed = []
        for e in rule['roles']:
            j, p, n = (e[k] + 1 for k in ('target', 'plus', 'minus'))
            state, current = f's{j}_prev', f'ice{j}_prev'
            u, v = f'vce{p}_prev', f'vce{n}_prev'
            in_range = op('and', op('gt', u, -bound), op('gt', bound, v))
            high = op('and', in_range, op('gt', op('sub', v, u), threshold))
            minus_zero = op('gt', op('signbit', current), op('neg', current))
            peers = op('add', f's{p}_prev', f's{n}_prev')
            active = op('and', op('gt', 2., state), op('gt', state, peers))
            hold = op('and', active, op('and', minus_zero, high))
            prior = outputs[j-1]
            proposed.append(op('where', prior, prior, hold))
        conflict = op('and', *proposed)
        for role, value in zip(rule['roles'], proposed):
            j = role['target']
            outputs[j] = op('where', conflict, outputs[j], value)
    return dict(model, rules=outputs)
