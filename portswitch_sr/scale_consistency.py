"""Reconcile current and drop units with the measured voltage coordinate.

This optional diagnostic is invariant to an unknown common scale. It cannot
attribute a sensor fault. One call represents one continuous trajectory.
"""
import numpy as np

from portswitch_sr.absolute_gain import _resolve


def reconcile_scales(X, names, G, B, *, trusted_law=False, prefix=256):
    """Return a copy plus a causal consistency report for the given history.

    Assumes an independently calibrated, stationary branch law, one positive
    current gain per line and its two devices, a shared voltage gain, and a
    constant drop signal. Current and drop ratios reference measured voltage.
    No prior path labels or gates are used for calibration or confidence.
    """
    x = np.asarray(X, float)
    names = list(names)
    if x.ndim != 2 or x.shape[1] != len(names) or not np.isfinite(x).all():
        raise ValueError("Expected finite rows with matching signal names")
    if type(trusted_law) is not bool:
        raise ValueError("Specify branch-law trust as a boolean")
    ports, blocks = _resolve(names)
    if type(prefix) is not int or prefix < len(ports):
        raise ValueError("Insufficient prefix")
    G, B = np.asarray(G, float), np.asarray(B, float)
    if (G.shape != (3,) or B.shape != (3,) or not np.isfinite([G, B]).all()
            or len(set(G)) != 3 or not (G > 0).all()):
        raise ValueError("Expected three distinct positive branch slopes and finite drop terms")

    n = len(ports)
    out = x.copy()
    meta = dict(applied=False, corrected_rows=0, prefix=prefix, absolute_scale_identified=False)

    def skip(reason):
        return out, dict(meta, reason=reason)

    if not trusted_law:
        return skip("unverified branch law")
    if len(x) <= prefix:
        return skip("no post-prefix rows")

    tol = np.sqrt(np.finfo(float).eps)
    slot = names.index("vfvd")
    drop = x[:, slot]
    if drop[0] < 0 or not np.all(drop[:prefix] == drop[0]):
        return skip("invalid or changing drop in prefix")
    lc, ic, vc, _ = blocks[0]
    line = x[:prefix, lc]
    scale = np.max(abs(line))
    if not scale:
        return skip("no current excitation")
    try:
        _, s, vt = np.linalg.svd(line/scale, full_matrices=False)
    except np.linalg.LinAlgError:
        return skip("line decomposition failed")
    if (not np.isfinite(s).all() or s[-2] < .05*s[0] or s[-1] > tol*s[-2]
            or not (np.all(vt[-1] > 0) or np.all(vt[-1] < 0))):
        return skip("no unique positive current constraint")

    i, u = x[:prefix, ic], x[:prefix, vc]
    with np.errstate(invalid="ignore", over="ignore"):
        term = u[..., None]*G
        offset = drop[0]*B
        width = .1*(abs(i[..., None])+abs(offset))
        possible = abs(i[..., None]-term-offset) <= width
    if not np.isfinite(term).all() or not np.isfinite(offset).all():
        return skip("nonfinite branch reference")
    unique = possible.sum(axis=2) == 1
    if not unique.any(axis=0).all():
        return skip("missing unambiguous support")
    meta["support"] = unique.sum(axis=0).tolist()
    row, col = np.nonzero(unique)
    states = np.argmax(possible[row, col], axis=1)
    # One scale per phase, plus the drop scale only when observable.
    include_drop = bool(drop[0] > 0)
    design = np.zeros((len(row), n+int(include_drop)))
    design[np.arange(len(row)), col//2] = i[row, col]
    if include_drop:
        design[:, -1] = -offset[states]
    target = term[row, col, states]
    norms = np.max(abs(design), axis=0)
    if not np.all(norms > 0):
        return skip("unobservable scale parameter")
    try:
        coeff, _, rank, singular = np.linalg.lstsq(design/norms, target, rcond=None)
    except np.linalg.LinAlgError:
        return skip("branch fit failed")
    if rank != len(norms) or singular[-1] < .05*singular[0]:
        return skip("poorly separated scale parameters")
    with np.errstate(over="ignore", invalid="ignore"):
        coeff = coeff/norms
    if not np.isfinite(coeff).all() or np.max(abs(coeff-1)) > .1:
        return skip("outside correction range")
    coeff[abs(coeff-1) <= 1e-10] = 1.
    current = coeff[:n]
    multiplier = float(coeff[-1]) if include_drop else 1.
    meta.update(current_factors=dict(zip(ports, current.tolist())),
                drop_factor=multiplier if include_drop else None,
                design_ratio=float(singular[-1]/singular[0]))
    null = vt[-1]/vt[-1].mean()
    if np.max(abs(current/current.mean()-null)) > tol:
        return skip("line and branch fits disagree")

    valid = drop == drop[0]
    device = np.repeat(current, 2)

    def bounded(error, bound):
        return ((abs(error) <= tol*bound) & np.isfinite(bound)).all(axis=1)

    with np.errstate(over="ignore", invalid="ignore"):
        adjusted_drop = drop*multiplier
        for lc, ic, vc, dc in blocks:
            line, branch = x[:, lc], x[:, ic]
            voltage, bus = x[:, vc], x[:, dc, None]
            up, low = branch[:, ::2], branch[:, 1::2]
            high, bottom = voltage[:, ::2], voltage[:, 1::2]
            corrected = line*current
            adjusted = branch*device
            valid &= bounded(up-low-line, abs(up)+abs(low)+abs(line))
            valid &= bounded(high+bottom-bus, abs(high)+abs(bottom)+abs(bus))
            valid &= bounded(corrected.sum(axis=1, keepdims=True),
                             abs(corrected).sum(axis=1, keepdims=True))
            law = np.zeros_like(adjusted, dtype=bool)
            for g, b in zip(G, B):
                slope, intercept = voltage*g, adjusted_drop[:, None]*b
                size = abs(adjusted)+abs(slope)+abs(intercept)
                law |= (abs(adjusted-(slope+intercept)) <= tol*size) & np.isfinite(size)
            valid &= law.all(axis=1)
    stop = int(np.flatnonzero(~valid)[0]) if not valid.all() else len(x)
    meta['first_invalid'] = stop if stop < len(x) else None
    if stop <= prefix:
        return skip("constraint failed in prefix or at first use")
    if np.all(coeff == 1):
        return skip("unity within numerical tolerance")
    for lc, ic, _, _ in blocks:
        out[prefix:stop, lc] *= current
        out[prefix:stop, ic] *= device
    out[prefix:stop, slot] = adjusted_drop[prefix:stop]
    meta.update(applied=True, corrected_rows=stop-prefix,
                reason="constraint lost" if stop < len(x) else "reconciled")
    return out, meta
