"""Export an experimental two-way current estimate for signed FP16 replay.

Fit on unrounded groups. Keep vfvd unrounded at replay. The voltage
midpoints have no error margin. No bundled predictor uses this diagnostic.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from examples.conduction import _split
from examples.paired_current import fit_current, midpoint_model
from portswitch_sr.physics import Trace, op
from portswitch_sr.search import permute


def _reverse_pair(env, pair, orders):
    """Invert i_n = i_p - i_j to recover i_j when p and n are off."""
    first, second = pair['roles']
    roles = [(a['minus'], a['plus'], a['target']) for a in (first, second)]
    if not any(all(order[k]-1 == z and order[z]-1 == k
                   for k, z in zip(*roles)) for order in orders):
        return None
    drop = env['vfvd']
    samples = []
    for j, p, n in roles:
        for k in (j, p, n):
            valid = (0, 1) if k == n else (0, 1, 2)
            if not np.isin(env[f's{k+1}_prev'], valid).all():
                raise ValueError("Invalid previous branch state")
        off = env[f's{n+1}_prev'] == 0
        voltage = env[f'vce{n+1}_prev'] + drop
        use = off & (abs(voltage) > 1e-8)
        if use.sum() < 8:
            return None
        samples.append(env[f'ice{n+1}_prev'][use] / voltage[use])
    gain = float(np.median(np.concatenate(samples)))
    if not 0 < gain < np.inf:
        return None
    # Fit a common scale for the two blocking laws. Only fold the
    # conductance ratio into an integer if the data support that ratio.
    ratio = pair['gain'] / gain
    if not np.isfinite(ratio):
        return None
    scale = round(ratio)
    if scale <= 0 or not np.isclose(scale, ratio, rtol=1e-10, atol=0.):
        return None
    reverse = []
    for j, p, n in roles:
        off = env[f's{n+1}_prev'] == 0
        u, v = env[f'vce{p+1}_prev'], env[f'vce{n+1}_prev']
        # The ungated blocking law models the bias as g * vfvd. With
        # zero drop throughout a fit, that bias is unidentifiable.
        if np.max(abs((gain*(v + drop) - env[f'ice{n+1}_prev'])[off])) > 1e-12:
            return None
        mask = off & (env[f's{j+1}_prev'] == 1) & (env[f's{p+1}_prev'] == 0)
        if not mask.any():
            return None
        error = gain*(scale*u[mask] - v[mask] - drop[mask]) - env[f'ice{j+1}_prev'][mask]
        if not np.isfinite(error).all() or np.max(abs(error)) > 3e-12:
            return None
        reverse.append(dict(target=j, plus=p, minus=n, support=int(mask.sum())))
    return dict(gain=gain, scale=scale, drop_observed=bool(np.any(drop != 0)),
                roles=reverse)


def fit_reverse(train, specs):
    """Identify disjoint mirrored KCL triples using the supplied fit groups."""
    env = dict(zip(train.names, train.X.T))
    if 'vfvd' not in env or not np.isfinite(env['vfvd']).all():
        raise ValueError("Expected a finite forward drop")
    orders = [permute(train.names, s, len(train.channels))[1] for s in specs]
    if not orders:
        return []
    rules = []
    for pair in fit_current(train, specs):
        reverse = _reverse_pair(env, pair, orders)
        if reverse is not None:
            rules.append(dict(pair, reverse=reverse))
    return rules


def _substitute(expr, key, value):
    if isinstance(expr, (list, tuple)):
        return op(expr[0], *(_substitute(x, key, value) for x in expr[1:]))
    return value if expr == key else expr


def reverse_model(model, rules, *, release_only=False):
    """Edit only the affected conduction tests. Preserve every carrier path.

    The default substitutes one current in its own conduction predicate.
    Set release_only to also require that the old predicate was true.
    """
    if not rules:
        raise ValueError("Missing mirrored current relations")
    trial = midpoint_model(model, rules, fold=True)
    bindings = dict(model.get('bindings', ()))
    used = set()
    for pair in rules:
        reverse = pair['reverse']
        scale, gain = reverse['scale'], reverse['gain']
        if not (type(scale) is int and scale > 0 and 0 < gain < np.inf):
            raise ValueError("Invalid blocking law")
        expected = {(r['minus'], r['plus'], r['target']) for r in pair['roles']}
        for r in reverse['roles']:
            j, p, n = (r[k] for k in ('target', 'plus', 'minus'))
            if ((j, p, n) not in expected or j in used or
                    not all(type(k) is int and 0 <= k < len(model['rules']) for k in (j, p, n)) or
                    len({j, p, n}) != 3 or
                    any(f'G{k+1}' not in model['inputs'] for k in (j, p))):
                raise ValueError("Mismatched or ambiguous KCL relation")
            used.add(j)
            expected.remove((j, p, n))
            on, path = _split(model['rules'][j], j)
            if path is None:
                raise ValueError("Expected a separate carrier path")
            key = f'recovered_ice{j+1}_prev'
            if key not in bindings:
                raise ValueError("Expected a recovered-current binding")
            # Previous states are nonnegative integers. Only (1,0,0) passes.
            neighbours = op('add', f's{p+1}_prev', f's{n+1}_prev')
            active = op('gt', 1, op('add', neighbours, op('abs', op('sub', f's{j+1}_prev', 1))))
            weighted = op('mul', float(scale), f'vce{p+1}_prev')
            voltage = op('sub', op('sub', weighted, f'vce{n+1}_prev'), 'vfvd')
            current = op('where', active, op('mul', gain, voltage), key)
            new = _substitute(on, key, current)
            if release_only:
                new = op('and', on, new)
            trial['rules'][j] = op('mul', new, path)
        if expected:
            raise ValueError("Missing mirrored role")
    return trial


def main():
    from portswitch_sr.compact import compact_export

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-only', action='store_true',
                        help='Veto new gated turn-ons at the same input history')
    for k in ('model', 'fit_groups', 'plan', 'output'):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    model = json.loads(args.model.read_bytes())
    data = Trace.read(args.fit_groups)
    plan = json.loads(args.plan.read_bytes())
    if model['inputs'] != data.names or model['channels'] != data.channels:
        raise ValueError("Mismatched trace schema")
    rules = fit_reverse(data, plan['common']['symmetries'])
    trial = reverse_model(model, rules, release_only=args.release_only)
    compact_export(trial, args.output, factor=True)
    with (args.output/'experiment.json').open('x', encoding='utf8') as f:
        json.dump(dict(signed_binary16_only=True, margin=False, formal_acceptance=False,
                       release_only=args.release_only, pairs=rules), f, indent=2)


if __name__ == '__main__':
    main()
