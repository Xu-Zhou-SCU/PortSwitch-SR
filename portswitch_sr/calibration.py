"""Fit real thresholds only on the training mask. No label-derived terminals at inference."""
import numpy as np
from .physics import op, evaluate


def calibrate(env, rows, target):
    """Optimize a single strict comparison in either direction on measured quantities."""
    y = target[rows]
    if not y.size or y.all() or not y.any():
        return
    signed = np.where(y, 1, -1)
    # Bound the work per channel by using an equally spaced training-only sample.
    stride = max(1, len(rows)//16000)
    sample, signed = rows[::stride], signed[::stride]
    for key in env:
        if not key.startswith(('ice','io','vce')) or not key.endswith('_prev'):
            continue
        diff = op('sub', key, key+'2')
        hat = op('add', key, diff)
        for expr in (key, diff, hat, op('abs',key), op('abs',hat)):
            x = evaluate(expr, env)[sample]
            order = x.argsort()
            sx = x[order]
            positions = np.flatnonzero(sx[:-1] < sx[1:])
            if not len(positions):
                continue
            balance = signed[order].cumsum()[positions]
            for k in set((balance.argmin(), balance.argmax())):
                p = positions[k]
                t = float(sx[p]/2 + sx[p+1]/2)
                if t == sx[p+1]:
                    t = float(sx[p])
                yield op('gt', expr, t)
