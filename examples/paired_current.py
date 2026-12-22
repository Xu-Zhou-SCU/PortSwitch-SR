"""Recover previous current from two blocking neighbours in a learned KCL row.

Development diagnostic for signed binary16 histories. The largest observed
turn-off current on a fit split is not a physical limit. No online default
uses these estimates.
"""

import numpy as np

from examples.pair_support import fit_pair_locks
from examples.release_margin import _drive, _rounded
from portswitch_sr.dual_ports import fit_ports
from portswitch_sr.search import permute


def neighbours(info, names, j):
    """Find one unambiguous relation i[j] = i[p] - i[n] with two gated peers."""
    found = set()
    for row, line in zip(info['C'], info['L']):
        if not row[j] or any(line):
            continue
        rest = [k for k, a in enumerate(row) if a and k != j]
        if len(rest) != 2 or any(f'G{k+1}' not in names for k in rest):
            continue
        p = [k for k in rest if row[k] == -row[j]]
        n = [k for k in rest if row[k] == row[j]]
        if len(p) == len(n) == 1:
            found.add((p[0], n[0]))
    return next(iter(found)) if len(found) == 1 else None


def _history(env, j, p, n):
    def column(k, stem):
        return env[f'{stem}{k+1}_prev']
    active = (column(j, 's') == 1) & (column(p, 's') == 0) & (column(n, 's') == 0)
    return active, column(j, 'ice'), column(p, 'vce'), column(n, 'vce')


def _slope(env, k):
    off = env[f's{k+1}_prev'] == 0
    v, i = (env[f'{name}{k+1}_prev'][off] for name in ('vce', 'ice'))
    strong = abs(v) > 1e-8
    if strong.sum() < 8:
        return None
    g = float(np.median(i[strong]/v[strong]))
    if 0 < g < np.inf and np.max(abs(g*v-i)) <= 1e-12:
        return g
    return None


def fit_current(train, specs):
    """Fit from the supplied development groups only, with no target lookup at replay."""
    n = len(train.channels)
    maps, orders = zip(*(permute(train.names, spec, n) for spec in specs))
    pairs = fit_pair_locks(train, np.unique(train.group), orders)
    if not pairs:
        return []
    env = dict(zip(train.names, train.X.T))
    info = fit_ports(env, train.group, n, maps)
    output = []
    for pair in pairs:
        entries, limits, gains = [], [], []
        for j in pair:
            peers = neighbours(info, train.names, j)
            if peers is None or not np.isin(train.y[:, j], [0, 1]).all():
                break
            p, k = peers
            slopes = [_slope(env, z) for z in peers]
            if None in slopes:
                break
            gains.extend(slopes)
            active, i, u, v = _history(env, j, p, k)
            weak = active & (i < 0) & (_rounded(i) == 0)
            off = weak & (train.y[:, j] == 0)
            if not off.any():
                break
            limits.append(float((-i[off]).max()))
            entries.append(dict(target=j, plus=p, minus=k, off=int(off.sum()),
                                held=int((weak & ~off).sum())))
        if len(entries) != 2 or not any(e['held'] for e in entries):
            continue
        g = float(np.median(gains))
        if not np.allclose(gains, g, rtol=1e-10, atol=0.):
            continue
        for e in entries:
            active, i, u, v = _history(env, e['target'], e['plus'], e['minus'])
            if np.max(abs(i[active] - g*(u[active]-v[active]))) > 3e-12:
                break
        else:
            output.append(dict(roles=entries, gain=g, limit=max(limits)))
    return output


def holds(names, x, width, rules, *, margin=True):
    """Return a mask of proposed continuations per branch, before the pair veto."""
    env = dict(zip(names, x.T))
    out = np.zeros((len(x), width), dtype=bool)
    for rule in rules:
        for e in rule['roles']:
            j = e['target']
            active, i, u, v = _history(env, j, e['plus'], e['minus'])
            mask = active & (i == 0.) & np.signbit(i)
            if not mask.any():
                continue
            if margin:
                # Lower bound on -(u - v). The drop cancels in the difference.
                lo, _ = _drive(u[mask], 0., True)
                _, hi = _drive(v[mask], 0., True)
                evidence = rule['gain']*(lo-hi) - 3e-12
            else:
                evidence = rule['gain']*(v[mask]-u[mask])
            out[mask, j] |= evidence > rule['limit']
    return out



def delta_limit(gain, limit):
    """Largest binary16 difference grid point with gain * delta <= limit.

    Binary16 differences have a common spacing of 2**-24. The entire
    signed range fits exactly in binary64. Binary search evaluates the
    same rounded product as replay, including equality at the boundary.
    """
    gain, limit = float(gain), float(limit)
    if not (0 < gain < np.inf and 0 <= limit < np.inf):
        raise ValueError("Expected positive gain and nonnegative finite limit")
    unit = 2.**-24
    low, high = 0, 2 * 65504 * (1 << 24) + 1
    while high - low > 1:
        mid = (low + high) // 2
        if gain * (mid * unit) > limit:
            high = mid
        else:
            low = mid
    return low * unit


def midpoint_model(model, rules, *, fold=False):
    """Make a diagnostic copy for signed binary16 replay, with no input margin.

    Members must be binary. Keep the existing state whenever a proposed
    continuation would turn on both branches. Require disjoint pairs.
    Folding requires binary target histories and ternary neighbour states.
    """
    from portswitch_sr.physics import op

    outputs = list(model['rules'])
    used = set()
    for pair in rules:
        a, b = pair['roles']
        ids = [a['target'], b['target']]
        if len(set(ids)) != 2 or used.intersection(ids):
            raise ValueError("Expected disjoint pairs")
        used.update(ids)
        tests = []
        if fold:
            threshold = delta_limit(pair['gain'], pair['limit'])
        for e in (a, b):
            j, p, n = (e[key]+1 for key in ('target', 'plus', 'minus'))
            if not 1 <= j <= len(outputs) or f'G{j}' in model['inputs']:
                raise ValueError("Expected ungated target")
            current = f'ice{j}_prev'
            negative_zero = op('gt', op('signbit', current), op('neg', current))
            delta = op('sub', f'vce{n}_prev', f'vce{p}_prev')
            if fold:
                neighbours_on = op('add', f's{p}_prev', f's{n}_prev')
                active = op('gt', f's{j}_prev', neighbours_on)
                high = op('gt', delta, threshold)
            else:
                off = op('not', op('or', f's{p}_prev', f's{n}_prev'))
                active = op('and', f's{j}_prev', off)
                high = op('gt', op('mul', pair['gain'], delta), pair['limit'])
            tests.append(op('and', negative_zero, op('and', active, high)))
        if fold:
            proposed = [op('or', outputs[j], test) for j, test in zip(ids, tests)]
            conflict = op('and', *proposed)
            for j, value in zip(ids, proposed):
                outputs[j] = op('where', conflict, outputs[j], value)
            continue
        for k, j in enumerate(ids):
            other = op('or', model['rules'][ids[1-k]], tests[1-k])
            outputs[j] = op('or', outputs[j], op('and', tests[k], op('not', other)))
    return dict(model, rules=outputs)


def main():
    """Export one development fold for a separate FP16 replay."""
    import argparse
    import json
    from pathlib import Path
    from portswitch_sr.compact import compact_export
    from portswitch_sr.physics import Trace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', action='store_true',
                        help='Precompute the signed binary16 difference threshold')
    for key in ('model', 'fit_groups', 'plan', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    model = json.loads(args.model.read_bytes())
    data = Trace.read(args.fit_groups)
    if model['inputs'] != data.names or model['channels'] != data.channels:
        raise ValueError("Mismatched trace schema")
    plan = json.loads(args.plan.read_bytes())
    rules = fit_current(data, plan['common']['symmetries'])
    if not rules:
        raise ValueError("Insufficient support for a pair")
    if args.fold:
        for rule in rules:
            for e in rule['roles']:
                k = data.names.index(f"s{e['target']+1}_prev")
                if not np.isin(data.X[:, k], [0, 1]).all():
                    raise ValueError("Expected binary ungated histories")
    compact_export(midpoint_model(model, rules, fold=args.fold), args.output, factor=True)
    with (args.output/'experiment.json').open('x', encoding='utf8') as f:
        json.dump(dict(signed_binary16_only=True, margin=False, folded=args.fold,
                       formal_acceptance=False, pairs=rules), f, indent=2)


if __name__ == '__main__':
    main()
