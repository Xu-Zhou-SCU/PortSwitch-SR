"""Study signed-zero histories on interchangeable, ungated diode branches.

Fit on unrounded development groups. Apply only to known binary16 histories
with signed zeros preserved. The forward drop is an unrounded parameter.
A fitted maximum is empirical, not a safety bound on a new excitation.
"""

import numpy as np

from portswitch_sr.quant_roles import _orbits


def _histories(names, x, role):
    i, v, older, s, z = (x[:, names.index(k)] for k in
                         (f'ice{role}_prev', f'vce{role}_prev',
                          f'vce{role}_prev2', f's{role}_prev', 'vfvd'))
    return i, v, older, s, z


def _rounded(a):
    with np.errstate(over='ignore'):
        b = a.astype(np.float16)
    if not np.isfinite(b).all():
        raise ValueError("Nonfinite binary16 history")
    return b


def _drive(v, drop, interval):
    """Enclose -(v + drop) for a signed cell, including finite overflow edges."""
    b = _rounded(v)
    if not np.array_equal(v, b):
        raise ValueError("Expected binary16 voltage history")
    if not interval:
        return -(v + drop), -(v + drop)
    with np.errstate(over='ignore'):
        l = np.nextafter(b, np.float16(-np.inf)).astype(float)
        h = np.nextafter(b, np.float16(np.inf)).astype(float)
    l = (np.maximum(l, -65536.) + v)*.5
    h = (np.minimum(h, 65536.) + v)*.5
    l[(v == 0) & ~np.signbit(v)] = 0.
    h[(v == 0) & np.signbit(v)] = -0.
    return -(h + drop), -(l + drop)


def fit_margin(data, orders, *, separate=False, both_on=False):
    """Pool the largest reverse drive preceding turn-off in each orbit.

    Require measured turn-offs on every member and some continuations.
    Use both_on for a stricter test requiring continuations on every member.
    Keep changing polarity and decaying current distinct when separate.
    """
    if not orders or any(len(o) != len(data.channels) for o in orders):
        raise ValueError("Expected complete device permutations")
    records = []
    for roles in _orbits(orders):
        if any(f'G{j}' in data.names for j in roles):
            continue
        for j in roles:
            if not np.isin(data.y[:, j-1], (0, 1)).all():
                raise ValueError("Expected binary ungated states")
        for trend in (('entry', 'decay') if separate else ('pooled',)):
            counts = []
            maxima = []
            for j in roles:
                i, v, older, s, z = _histories(data.names, data.X, j)
                d, prev = -(v+z), -(older+z)
                mask = (s == 1) & (i < 0) & (_rounded(i) == 0) & (d > 0)
                if trend != 'pooled':
                    mask &= (prev < 0) if trend == 'entry' else (prev > d)
                off = mask & (data.y[:, j-1] == 0)
                counts.append([int(off.sum()), int((mask & ~off).sum())])
                if off.any():
                    maxima.append(float(d[off].max()))
            enough = len(maxima) == len(roles) and (all if both_on else any)(
                n > 0 for _, n in counts)
            records.append(dict(roles=roles, trend=trend, counts=counts,
                                limit=max(maxima) if enough else None))
    return records


def continuations(names, x, width, records, *, interval=True):
    """Return extra conduction evidence, without replacing conducting states."""
    out = np.zeros((len(x), width), dtype=bool)
    for rule in records:
        limit = rule['limit']
        if limit is None:
            continue
        trend = rule['trend']
        if trend not in ('entry', 'decay', 'pooled') or not 0 < limit < np.inf:
            raise ValueError("Invalid margin")
        for j in rule['roles']:
            if not 1 <= j <= width or f'G{j}' in names:
                raise ValueError("Expected ungated role")
            i, v, older, s, z = _histories(names, x, j)
            active = (s == 1) & (i == 0) & np.signbit(i)
            if not active.any():
                continue
            low, high = _drive(v[active], z[active], interval)
            l, h = _drive(older[active], z[active], interval)
            eligible = ((trend != 'decay') & (h < 0)) | ((trend != 'entry') & (l > high))
            out[active, j-1] |= (low > limit) & eligible
    return out
