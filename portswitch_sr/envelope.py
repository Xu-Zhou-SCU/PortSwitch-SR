"""Small families of exact inner separators with agreement outside fit data."""
import re
import numpy as np

from .guard import _blocked, _held_domain, _mask
from .physics import depth, evaluate, op
from .refine import _contexts, _cut


def validate_settings(order, envelope, support):
    if type(order) is not int or order not in (0, 1, 2):
        raise ValueError("x_series_order must be 0, 1 or 2")
    if envelope not in ('off', 'edge', 'hold', 'both', 'midpoint', 'extremes'):
        raise ValueError('Unknown x_envelope mode')
    if type(support) is not int or support < 2:
        raise ValueError("x_event_support must be an integer >= 2")


def _all(nodes):
    while len(nodes) > 1:
        nodes = [op('and', nodes[k], nodes[k+1]) if k+1 < len(nodes) else nodes[k]
                 for k in range(0, len(nodes), 2)]
    return nodes[0]


def _endpoints(bank, anchors):
    """Retain extreme slopes for each orientation and fitted ON support.

    For a fixed supporting point (x0, d0), the signed excess is affine
    in slope k: sign * ((x-x0) + k*(d-d0)). Its minimum and maximum occur
    at the endpoints. This is a search option. Rounded comparisons near
    equality may differ, so evaluate both models on complete trajectories.
    """
    ends = {}
    for index, key in enumerate(anchors):
        first, _ = ends.get(key, (index, index))
        ends[key] = (first, index)
    return [bank[i] for i in sorted({i for pair in ends.values() for i in pair})]


def _cuts(env, x, delta, mask, y, train, valid, span, support, midpoint, *, anchors=None):
    fit, check = train & mask, valid & mask
    if min(int((fit & y).sum()), int((fit & ~y).sum())) < support or not check.any():
        return []
    rows = np.flatnonzero(fit | check)
    left, right = evaluate(x, env)[rows], evaluate(delta, env)[rows]
    on, off = (fit & y)[rows], (fit & ~y)[rows]
    bank = []
    for k in range(-4*span, 4*span+1):
        z = left + (k/4)*right
        if not np.isfinite(z).all():
            continue
        for sign in (1, -1):
            score = sign*z
            lo, hi = float(score[off].max()), float(score[on].min())
            if lo >= hi:
                continue
            # Default to the least ON score. No label is interpolated across the gap.
            bound = _cut(lo, hi) if midpoint else hi
            prediction = score > bound if midpoint else score >= bound
            if np.any(prediction != y[rows]):
                continue
            signal = op('add', x, op('mul', k/4, delta)) if k else x
            if sign < 0:
                signal = op('sub', 0, signal)
            cut = op('gt', signal, bound) if midpoint else op('not', op('gt', bound, signal))
            bank.append(cut)
            if anchors is not None:
                # Rows identify equal support only within this fit. Export
                # the two original predicates, never a row or group index.
                anchors.append((sign, int(np.argmin(score[on]))))
    return bank


def envelope_x(expr, channel, env, y, train, valid, *, mode, support, span, rails, eps_i, max_depth):
    """Only change an X label when the selected family agrees."""
    ports = [k for k in env if re.fullmatch(r'io\d*_prev', k)]
    gates = [k for k in env if re.fullmatch(r'G[1-9]\d*', k)]
    if mode == 'off' or eps_i <= 0 or len(ports) != 1 or not gates:
        return expr, []
    port, gate = ports[0], f'G{channel}'
    i, u = f'ice{channel}_prev', f'vce{channel}_prev'
    loaded = op('gt', op('abs', port), eps_i)
    if gate in env:
        loaded = op('and', loaded, op('not', op('pos', gate)))
    held = _held_domain(env)
    domains = []
    if mode != 'edge' and held is not None and port+'2' in env:
        context = op('and', loaded, op('and', held, op('gt', op('sub', 0, i), eps_i)))
        domains.append(('hold', context, (port, i), op('sub', port, port+'2')))
    if mode != 'hold' and rails:
        weak = op('not', op('gt', op('abs', i), eps_i))
        context = op('and', loaded, op('and', weak, op('not', _blocked(gates))))
        for edge in _contexts(env):
            if edge is not None:
                domains.append(('edge', op('and', context, edge), (u,), op('sub', *rails)))
    edits, seen = [], set()
    for kind, context, signals, delta in domains:
        mask = _mask(context, env, y.shape)
        key = (kind, np.packbits(mask & train).tobytes())
        if key in seen:
            continue
        seen.add(key)
        for signal in signals:
            anchors = [] if mode == 'extremes' else None
            bank = _cuts(env, signal, delta, mask, y, train, valid, span, support,
                         mode == 'midpoint', anchors=anchors)
            if not bank:
                continue
            if anchors is not None:
                bank = _endpoints(bank, anchors)
            # Edge evidence can add a missing path. A hold also permits a
            # unanimous veto. Disagreement leaves the original decision intact.
            retain = expr
            if kind == 'hold':
                retain = op('and', expr, op('not', op('and', context, _blocked(bank))))
            rule = op('or', retain, op('and', context, _all(bank)))
            if depth(rule) > max_depth:
                continue
            old = _mask(expr, env, y.shape) != y
            new = _mask(rule, env, y.shape) != y
            if np.any((train | valid) & ~old & new):
                continue
            edits.append(dict(kind='envelope', domain=kind, signal=signal, votes=len(bank),
                              fit_on=int((train & mask & y).sum()), fit_off=int((train & mask & ~y).sum()),
                              fit_gain=int((train & old & ~new).sum()),
                              validation_gain=int((valid & old & ~new).sum())))
            if anchors is not None:
                edits[-1].update(original_votes=len(anchors), supports=len(set(anchors)))
            expr = rule
            break
    return expr, edits
