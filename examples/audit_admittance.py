"""Retrospective one-change diagnostic on completed, uniformly sampled ports.

The suffix includes observations after a possible change. Never use the
returned index, slopes or fitted residuals as a real-time command.
"""
import argparse
import json

import numpy as np


def _history(voltage, current, fraction):
    v, i = (np.asarray(x, dtype=float) for x in (voltage, current))
    if v.ndim != 1 or v.shape != i.shape or not np.isfinite([v, i]).all():
        raise ValueError("Expected two aligned finite vectors")
    if not 0 < fraction < .5:
        raise ValueError("Expected a fraction strictly between zero and half")
    m = int(fraction * len(v))
    if m < 5 or len(v) - 2*m < 3:
        raise ValueError("Insufficient support in anchor or search windows")
    return np.column_stack((i[:-1], v[1:], v[:-1])), i[1:], m


def _fit(x, y):
    coeff, _, rank, sv = np.linalg.lstsq(x, y, rcond=None)
    if rank != 3 or sv[-1] <= np.sqrt(np.finfo(float).eps)*sv[0]:
        raise ValueError("Port history lacks independent excitation")
    return coeff


def scan(voltage, current, *, fraction=.2, reference=None):
    """Fit I[k] = a I[k-1] + b U[k] + c U[k-1] on two anchor windows.

    A reference pair, when supplied, must use the same units and sample
    period. With one transition assumed, omit one mixed-memory row at
    every candidate split. Return a zero-based index in the original input.
    """
    x, y, m = _history(voltage, current, fraction)
    a, b, n = (x, y, m) if reference is None else _history(*reference, fraction)
    early, late = _fit(a[:n-1], b[:n-1]), _fit(a[-n:], b[-n:])
    if np.allclose(early, late, rtol=1e-10, atol=0):
        raise ValueError("Indistinguishable port laws")
    with np.errstate(over='raise', invalid='raise'):
        before = (y - x @ early)**2
        after = (y - x @ late)**2
        scores = np.r_[0., np.cumsum(before[:-1])] + np.r_[np.cumsum(after[:0:-1])[::-1], 0.]
        # History row j uses completed sample j+1.
        indices = np.arange(m-1, len(y)-m)
        j = int(indices[np.argmin(scores[indices])])
        if not np.isfinite(scores).all() or np.ptp(scores[indices]) == 0:
            raise ValueError("Transition cannot be localized")
    return dict(omitted_index=j+1, early=early.tolist(), late=late.tolist(),
                delta_direct=float(late[1]-early[1]),
                delta_delayed=float((early[2]-late[2])/late[0]) if abs(late[0]) > 1e-12 else None,
                residual_sum_squares=float(scores[j]))


def read_csv(path):
    values = np.loadtxt(path, delimiter=',', ndmin=2)
    if values.shape[1] != 2:
        raise ValueError("Use a headerless CSV with voltage and current")
    return tuple(values.T)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', help='Headerless CSV, voltage and current in sample order')
    parser.add_argument('--reference', help='Optional separate anchor trace')
    parser.add_argument('--fraction', type=float, default=.2)
    args = parser.parse_args()
    pair = read_csv(args.reference) if args.reference else None
    result = scan(*read_csv(args.trace), fraction=args.fraction, reference=pair)
    print(json.dumps(result, indent=2, allow_nan=False))
