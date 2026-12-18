"""Offline precision study for measured electrical histories only.

A family uses one dtype for all delays and all interchangeable roles.
The returned arrays hold only the values of their corresponding columns.
No gain or scale estimate is inferred from the data being replayed.
"""
import re

import numpy as np


FAMILIES = ('branch_i', 'branch_v', 'port_i', 'dc_v')
_PATTERNS = (r'ice[1-9]\d*', r'vce[1-9]\d*', r'io\d*', r'(?:udc|Udcp\d+|Udcn\d+)')


def groups(names):
    if len(set(names)) != len(names):
        raise ValueError('Duplicate input columns')
    result = {k: [] for k in (*FAMILIES, 'other')}
    for j, name in enumerate(names):
        family = next((k for k, p in zip(FAMILIES, _PATTERNS)
                       if re.fullmatch(p+r'_prev(?:[2-9]|[1-9]\d+)?', name)), 'other')
        result[family].append(j)
    return result


def pack_history(x, names, widths):
    """Store by electrical family at 16, 32 or 64 bits per entry.

    Gates, previous states, forward drops and unknown names retain binary64.
    This lossy transform applies to binary64 arrays in model units.
    """
    if np.ma.is_masked(x):
        raise ValueError("Missing input values")
    x = np.asarray(x)
    if (x.ndim != 2 or x.shape[1] != len(names) or x.dtype != np.float64
            or not np.isfinite(x).all()):
        raise ValueError('Expected a finite binary64 matrix with one column per name')
    if not isinstance(widths, dict) or set(widths) != set(FAMILIES) or any(
            type(v) is not int or v not in (16, 32, 64) for v in widths.values()):
        raise ValueError('Specify 16, 32 or 64 bits for every electrical family')
    parts = {'columns': tuple(names)}
    for family, cols in groups(names).items():
        dtype = np.float64 if family == 'other' else np.dtype('float'+str(widths[family]))
        with np.errstate(over='ignore', under='ignore'):
            part = x[:, cols].astype(dtype)
        if not np.isfinite(part).all():
            raise ValueError('History exceeds the selected storage range')
        parts[family] = part
    return parts


def unpack_history(parts, names):
    """Reassemble a binary64 matrix in its original column order."""
    schema = groups(names)
    if parts.get('columns') != tuple(names):
        raise ValueError('Changed history column order')
    if set(parts) != set(schema) | {'columns'}:
        raise ValueError('Missing or extra column family')
    count = None
    for family, cols in schema.items():
        if np.ma.is_masked(parts[family]):
            raise ValueError("Missing stored values")
        a = np.asarray(parts[family])
        allowed = (np.float64,) if family == 'other' else (np.float16, np.float32, np.float64)
        if (a.dtype not in allowed or a.ndim != 2 or a.shape[1] != len(cols)
                or not np.isfinite(a).all()):
            raise ValueError('Invalid history block')
        if count is None:
            count = len(a)
            x = np.empty((count, len(names)), dtype=np.float64)
        if len(a) != count:
            raise ValueError('Mismatched history lengths')
        x[:, cols] = a
    return x
