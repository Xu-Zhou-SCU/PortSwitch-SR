"""Compare reductions on a *training* recurrence matrix.

This diagnostic returns no model. The three fits use the training residual
quantile of port_law._regression. Never substitute these results in replay.
"""
from hashlib import sha256
from math import sqrt

import numpy as np


def _sum(x):
    """A fixed adjacent-pair tree, carrying any unpaired value forward."""
    a = np.ascontiguousarray(x, dtype=np.float64)
    while a.size > 1:
        count = a.size // 2
        pairs = a[:2*count:2] + a[1:2*count:2]
        a = np.concatenate((pairs, a[-1:])) if a.size % 2 else pairs
    return float(a[0])


def _qr(x, y):
    """Twice orthogonalize each column without a library-dependent dot product."""
    count = x.shape[1]
    r = np.zeros((count, count))
    q = []
    scale = 0.
    for j in range(count):
        v = x[:, j].copy()
        for _ in range(2):
            for k, u in enumerate(q):
                t = _sum(u*v)
                r[k, j] += t
                v -= t*u
        norm = sqrt(_sum(v*v))
        scale = max(scale, norm)
        if not np.isfinite(norm) or norm <= scale*1.e-11:
            raise ValueError("Dependent or unscaled columns in reduction diagnostic")
        r[j, j] = norm
        q.append(v/norm)
    b = np.array([_sum(u*y) for u in q])
    for j in reversed(range(count)):
        for k in range(j+1, count):
            b[j] -= r[j, k]*b[k]
        b[j] /= r[j, j]
    return b


def _hash(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def audit(rows, order):
    """Compare ordinary least squares and fixed-order QR on identical inputs.

    Isolate the effects of the solver and of residual ordering by also
    retaining the ordinary solve with a fixed multiply-add sequence.
    """
    rows = np.asarray(rows, dtype=np.float64)
    if (order not in (1, 2) or rows.ndim != 2 or rows.shape[1] != 6
            or len(rows) < 6 or not np.isfinite(rows).all()):
        raise ValueError("Expected finite rows [I, U, I1, U1, I2, U2]")
    mat, target = rows[:, 1:2+2*order], rows[:, 0]
    report = dict(order=order, rows=len(rows), input_sha256=_hash(rows))
    for mode in ('original', 'ordered_residual', 'ordered_qr'):
        keep = np.ones(len(rows), dtype=bool)
        record = []
        for _ in range(3):
            x, y = mat[keep], target[keep]
            if mode == 'ordered_qr':
                b = _qr(x, y)
            else:
                b, _, rank, _ = np.linalg.lstsq(x, y, rcond=1.e-11)
                if rank != mat.shape[1]:
                    raise ValueError("Dependent columns in reduction diagnostic")
            if mode == 'original':
                predicted = mat @ b
            else:
                predicted = mat[:, 0]*b[0]
                for j in range(1, len(b)):
                    predicted += mat[:, j]*b[j]
            err = abs(predicted-target)
            if not np.isfinite(err).all():
                raise ValueError("Invalid residual in reduction diagnostic")
            keep = err <= np.quantile(err, .995)
            record.append(dict(used=len(x), retained=int(keep.sum()), mask=_hash(keep),
                               coefficients=_hash(b), residual=_hash(err),
                               rmse=sqrt(_sum(err*err)/len(err))))
        report[mode] = record
    return report
