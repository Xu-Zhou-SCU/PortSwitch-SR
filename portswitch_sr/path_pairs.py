"""Joint symbolic search for the carrier *inside* an enabled conducting path.

A signed involution maps the two measured roles into common coordinates.
Only recorded targets are used. The Boolean decision to conduct is separate.
"""
import re

import numpy as np

from .physics import cost, depth, evaluate, op


def validate_paths(mode, symmetries):
    if mode not in ('off', 'individual', 'paired', 'series', 'series_rails', 'series_port', 'series_branch',
                    'edge_port', 'held_port', 'margin_port'):
        raise ValueError('Unknown path_pairs mode')
    if mode != 'off' and not symmetries:
        raise ValueError('path_pairs requires declared role maps')


def _involution(names, mapping, order):
    """Check both the output permutation and the signed input permutation."""
    if any(order[k-1] != j for j, k in enumerate(order, 1)):
        return False

    def role(key):
        value = mapping.get(key, key)
        if isinstance(value, str):
            return value, 1
        if (isinstance(value, tuple) and value[:2] == ('mul', -1.)
                and len(value) == 3 and isinstance(value[2], str)):
            return value[2], -1
        raise ValueError('Expected a signed role permutation')

    for key in names:
        source, sign = role(key)
        back, second = role(source)
        if back != key or second != sign:
            return False
    return True


def _measurements(names, mapping):
    """Generate causal differences, mirror contrasts and short extrapolations."""
    for x in names:
        if not re.fullmatch(r'(?:ice\d+|io\d*|vce\d+)_prev', x):
            continue
        yield x
        yield op('abs', x)
        if x+'2' in names:
            delta = op('sub', x, x+'2')
            yield delta
            yield op('add', x, delta)
            yield op('abs', delta)
        other = mapping.get(x, x)
        if isinstance(other, str) and other != x:
            yield op('sub', x, other)
            yield op('add', x, other)
            yield op('sub', op('abs', x), op('abs', other))


def _splits(values, target):
    """Optimize both strict threshold orientations on fitting rows only."""
    if len(values) < 2 or not np.isfinite(values).all():
        return
    stride = max(1, len(values)//24000)
    x, y = values[::stride], target[::stride]
    order = x.argsort()
    ordered = x[order]
    cuts = np.flatnonzero(ordered[1:] > ordered[:-1])
    if len(cuts):
        scores = np.where(y[order], 1, -1).cumsum()[cuts]
        for i in dict.fromkeys((scores.argmin(), scores.argmax())):
            j = cuts[i]
            a, b = ordered[j:j+2]
            mid = a/2 + b/2
            yield float(mid if a <= mid < b else a)


def pair_paths(data, jobs, chosen, symmetries, mode, steps, width, max_depth, *,
               train=None, valid=None, rails=None, support=1, eps_i=0.):
    """Return path replacements and an audit trail. Never edit an on expression."""
    from .search import candidate_set, pack, permute, transform

    validate_paths(mode, symmetries)
    changes, records = {}, []
    if mode == 'off':
        return changes, records
    if mode in ('series', 'series_rails', 'series_port', 'series_branch', 'edge_port', 'held_port', 'margin_port'):
        from .series_path import series_paths
        if train is None or valid is None:
            raise ValueError('Series paths require training and validation masks')
        if mode in ('edge_port', 'held_port', 'margin_port'):
            from .complementary_path import complementary_paths
            series, records = series_paths(data, chosen, symmetries, train, valid, rails,
                                           'series_port', support, max_depth)
            extra, pairs = complementary_paths(data, chosen, symmetries, train, valid, eps_i,
                                               mode != 'edge_port', support, max_depth, series,
                                               prefer_partition=mode == 'margin_port')
            return {**series, **extra}, records + pairs
        return series_paths(data, chosen, symmetries, train, valid, rails, mode, support, max_depth)
    env = dict(zip(data.names, data.X.T))
    n = len(data.X)
    controls = [op('pos', k) for k in env if re.fullmatch(r'G\d+(?:_prev)?', k)]
    for spec in symmetries:
        mapping, order = permute(data.names, spec, len(data.channels))
        if not _involution(data.names, mapping, order):
            continue
        for j, other in enumerate(order):
            k = other - 1
            keys = ((j, 'igbt'), (k, 'igbt'))
            if j >= k or any(i not in jobs or i in changes for i in keys):
                continue
            masks = [jobs[i][:3] for i in keys]
            # A constant fit cannot establish that the two carrier paths agree.
            if any(not (tr & y) or not (tr & ~y) for tr, _, y in masks):
                continue
            originals = [chosen[i] for i in keys]
            fit, _, truth = (a | (b << n) for a, b in zip(*masks))

            def unpack(v):
                raw = np.frombuffer(v.to_bytes((2*n+7)//8, 'little'), dtype=np.uint8)
                return np.unpackbits(raw, bitorder='little')[:2*n].astype(bool)

            active = unpack(fit)
            y = unpack(truth)[active]

            def columns(expr):
                return np.concatenate([evaluate(e, env) for e in (expr, transform(expr, mapping))])

            bank = [(pack(columns(e) > .5), e) for e in controls]
            with np.errstate(over='ignore', invalid='ignore'):
                for expr in dict.fromkeys(_measurements(env, mapping)):
                    col = columns(expr)
                    if not np.isfinite(col).all():
                        continue
                    for cut in dict.fromkeys((0., *_splits(col[active], y))):
                        item = op('gt', expr, cut) if cut else op('pos', expr)
                        if max(depth(item), depth(transform(item, mapping))) <= max_depth:
                            bank.append((pack(col > cut), item))

            def assess(expr, mask):
                tr, va, target = mask
                wrong = pack(np.broadcast_to(evaluate(expr, env), n) > .5) ^ target
                return ((wrong & va).bit_count(), (wrong & tr).bit_count(), cost(expr))

            before = [assess(e, m) for e, m in zip(originals, masks)]
            best = list(originals)
            after = list(before)
            explored = 0
            for expr in candidate_set(bank, truth, fit, steps, width, max_depth):
                pair = (expr, transform(expr, mapping))
                if max(map(depth, pair)) > max_depth or isinstance(expr, (int, float)):
                    continue
                explored += 1
                scores = [assess(e, m) for e, m in zip(pair, masks)]
                # Neither role may trade more training/validation errors for size.
                allowed = [all(a <= b for a, b in zip(s, limit))
                           for s, limit in zip(scores, before)]
                if mode == 'paired':
                    if all(allowed) and tuple(map(sum, zip(*scores))) < tuple(map(sum, zip(*after))):
                        best, after = list(pair), scores
                else:
                    for i in range(2):
                        if allowed[i] and scores[i] < after[i]:
                            best[i], after[i] = pair[i], scores[i]
            changed = [e != old for e, old in zip(best, originals)]
            changes.update({key: expr for key, expr, ok in zip(keys, best, changed) if ok})
            records.append(dict(roles=[j+1, k+1], proposals=explored, before=before,
                                after=after, changed=changed))
    return changes, records
