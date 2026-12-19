"""Infer signed port voltages from completed electrical histories only.

This diagnostic enumerates small balanced sums. The chosen DC reference
is a convention. It does not identify a unique physical netlist.
"""
from itertools import combinations, permutations, product
import re

import numpy as np

from .port_share import _mapped


def _canon(row):
    return tuple(row if next(x for x in row if x) > 0 else [-x for x in row])


def _action(names, mapping):
    image = []
    for name in names:
        key, sign = _mapped(name+'_prev', mapping)
        if not key.endswith('_prev') or _mapped(name+'_prev2', mapping) != (key+'2', sign):
            raise ValueError('Inconsistent history mapping')
        image.append((names.index(key[:-5]), sign))
    if sorted(i for i, _ in image) != list(range(len(names))):
        raise ValueError('Expected signed permutation')
    return image


def _transfer(row, action):
    out = [0]*len(row)
    for x, (k, sign) in zip(row, action):
        out[k] = sign*x
    return _canon(out)


def _laws(columns, groups, names, n, mappings):
    mats = []
    for g in np.unique(groups):
        for lag in ('_prev', '_prev2'):
            x = np.stack([columns[k+lag][groups == g] for k in names], axis=0)
            peaks = abs(x).max(axis=1)
            good = (peaks > 0) & ((abs(x) > peaks[:, None]/256).sum(axis=1)*100 >= x.shape[1])
            mats.append((x, peaks, good))
    laws = set()
    with np.errstate(over='raise', invalid='raise'):
        for width in range(2, 5):
            for ids in combinations(range(len(names)), width):
                if ids[-2] >= n or not all(good[list(ids)].all() for _, _, good in mats):
                    continue
                for signs in product((-1, 1), repeat=width-1):
                    terms = list(zip(ids, (1, *signs)))
                    for x, peaks, _ in mats:
                        limit = 4096*np.finfo(float).eps*max(peaks[i] for i in ids)
                        if max(abs(sum(s*x[i, :64] for i, s in terms))) > limit:
                            break
                        if abs(sum(s*x[i] for i, s in terms)).max() > limit:
                            break
                    else:
                        row = [0]*len(names)
                        for i, s in terms:
                            row[i] = s
                        laws.add(tuple(row))
    actions = [_action(names, m) for m in mappings]
    while laws:
        closed = {r for r in laws if all(_transfer(r, a) in laws for a in actions)}
        if laws == closed:
            break
        laws = closed
    if not laws:
        raise ValueError('No supported orbit of balances')
    a = np.array(sorted(laws), dtype=np.int64)
    return a[:, :n], -a[:, n:]


def _references(b, e):
    # Integer sums and counts keep the zero tests exact.
    choices = []
    n = b.shape[1]
    for wanted in e.T:
        if not wanted.any():
            raise ValueError('Unobserved DC port')
        for width in range(1, n+1):
            options = [idx for idx in combinations(range(n), width)
                       if np.array_equal(b[:, idx].sum(axis=1), wanted)]
            if options:
                hit = np.bincount(np.ravel(options), minlength=n)
                choices.append((hit, len(options)))
                break
        else:
            raise ValueError('No nonnegative binary DC reference')
    return choices


def fit_ports(columns, groups, n, mappings):
    """Use only unquantized fitting groups. No targets or gate labels are read."""
    if type(n) is not int or not 2 <= n <= 12 or not mappings:
        raise ValueError('Expected two to twelve devices and signed mappings')
    groups = np.asarray(groups)
    if (groups.ndim != 1 or not groups.size or groups.dtype.kind not in 'iufU'
            or (groups.dtype.kind == 'f' and not np.isfinite(groups).all())):
        raise ValueError('Invalid fitting groups')

    def ports(pattern):
        keys = sorted(k[:-5] for k in columns if re.fullmatch(pattern+'_prev', k))
        if not 1 <= len(keys) <= 6:
            raise ValueError('Expected one to six measured ports per quantity')
        return keys

    w = ports(r'io\d*')
    p = ports(r'(?:Udc[pn]\d+|udc)')
    voltage = [f'vce{k+1}' for k in range(n)]
    current = [f'ice{k+1}' for k in range(n)]
    data = {}
    for k in voltage+current+p+w:
        for suffix in ('_prev', '_prev2'):
            name = k+suffix
            if name not in columns:
                raise ValueError('Missing history '+name)
            x = np.asarray(columns[name])
            if x.shape != groups.shape or x.dtype.kind != 'f' or not np.isfinite(x).all():
                raise ValueError('Invalid electrical column')
            data[name] = x.astype(float, copy=False)
    b, e = _laws(data, groups, voltage+p, n, mappings)
    c, l = _laws(data, groups, current+w, n, mappings)
    ranks = [int(np.linalg.matrix_rank(x)) for x in (b, c)]
    if (b @ c.T).any() or sum(ranks) != n:
        raise ValueError('Missing complementary orthogonal branch spaces')
    if np.linalg.matrix_rank(l) != len(w) or np.linalg.matrix_rank(e) != len(p):
        raise ValueError('Dependent port columns')
    choices = _references(b, e)
    pairs = {}
    for name, direction in zip(w, l.T):
        options = []
        for a, d in permutations(range(n), 2):
            if any(hits[a] != hits[d] for hits, _ in choices):
                continue
            for r in (1, 2):
                if np.array_equal(c[:, a]-c[:, d], -r*direction):
                    options.append((a, d, r))
        if not options:
            raise ValueError('No two-voltage direction for '+name)
        pairs[name] = options
    for mapping in mappings:
        order = _action(voltage, mapping)
        if order != _action(current, mapping) or any(s != 1 for _, s in order):
            raise ValueError('Inconsistent branch permutation')
        for name, (target, sign) in zip(w, _action(w, mapping)):
            mapped = {(order[a][0], order[d][0], r) if sign == 1 else
                      (order[d][0], order[a][0], r) for a, d, r in pairs[name]}
            if mapped != set(pairs[w[target]]):
                raise ValueError('Unmatched dual output directions')
    return dict(voltage=voltage, current=current, dc=p, lines=w, ranks=ranks,
                B=b.tolist(), E=e.tolist(), C=c.tolist(), L=l.tolist(),
                W=[(h/count).tolist() for h, count in choices], pairs=pairs)


def directions(info, v, *, skip_ties=False):
    """Compare original voltages directly. Zero denotes abstention."""
    if type(skip_ties) is not bool:
        raise ValueError('Expected boolean skip_ties')
    x = np.asarray(v)
    if (x.dtype.kind != 'f' or x.ndim != 2 or not len(x) or
            x.shape[1] != len(info['voltage']) or not np.isfinite(x).all()):
        raise ValueError('Expected a finite voltage matrix')
    result = []
    for k in info['lines']:
        pairs = info['pairs'][k]
        if not pairs:
            raise ValueError('No direction pairs')
        if not all(type(a) is int and type(d) is int and 0 <= a < x.shape[1]
                   and 0 <= d < x.shape[1] and a != d and r in (1, 2)
                   for a, d, r in pairs):
            raise ValueError('Invalid direction indices')
        # If ties are ignored, opposing strict votes still cancel to zero.
        # Uniform monotone rounding can remove a vote but cannot reverse it.
        combine = np.logical_or.reduce if skip_ties else np.logical_and.reduce
        high = combine([x[:, a] > x[:, d] for a, d, _ in pairs])
        low = combine([x[:, a] < x[:, d] for a, d, _ in pairs])
        result.append(high.astype(np.int8)-low.astype(np.int8))
    return np.column_stack(result)
