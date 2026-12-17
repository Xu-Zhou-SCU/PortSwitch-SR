"""Causal research estimator using an external voltage and admittance reference."""
import re
import numpy as np


def _resolve(names):
    if len(set(names)) != len(names) or 'vfvd' not in names:
        raise ValueError("Expected unique names and a known forward drop")
    ports = sorted(k[:-5] for k in names if re.fullmatch(r'io[1-9][1-9]_prev', k))
    ids = [j for line in ports for j in line[2:]]
    if len(ports) < 3 or len(set(ids)) != len(ids):
        raise ValueError("Expected disjoint two-branch line ports")
    positions = {key: i for i, key in enumerate(names)
                 if key.startswith(('io', 'ice', 'vce', 'udc'))}
    lags = {k[k.index('_prev'):] for k in positions if '_prev' in k}
    suffixes = ['_prev']+[f'_prev{j+1}' for j in range(1, len(lags))]
    if set(suffixes) != lags:
        raise ValueError("Incomplete lag sequence")
    blocks = []
    for lag in suffixes:
        def take(stems):
            try:
                return [positions.pop(k+lag) for k in stems]
            except KeyError as e:
                raise ValueError(f'Missing phase history {e.args[0]}') from e
        blocks.append((take(ports), take('ice'+s for s in ids),
                       take('vce'+s for s in ids), take(['udc'])[0]))
    if positions:
        raise ValueError("Unmatched current or voltage signals")
    return ports, blocks


def correct_absolute_gain(X, names, G, B, *, trusted_reference=False, prefix=256):
    """Calibrate one continuous trajectory. Does not use any state or output label.

    The independent calibration requires trusted VCE, UDC, forward drop and
    frozen G/B coefficients from the matching circuit in compatible units.
    Each phase must share a stationary gain across its line and branch currents.
    Returns a new array, preserving every sample in the fitting prefix.
    """
    x = np.asarray(X, dtype=float)
    names = list(names)
    if x.ndim != 2 or x.shape[1] != len(names) or not np.isfinite(x).all():
        raise ValueError('Expected finite rows of signals')
    if type(trusted_reference) is not bool:
        raise ValueError('Reference trust must be explicitly boolean')
    ports, blocks = _resolve(names)
    if type(prefix) is not int or prefix < len(ports):
        raise ValueError('Insufficient prefix length')
    G, B = np.asarray(G, float), np.asarray(B, float)
    if (G.shape != (3,) or B.shape != (3,) or not np.isfinite([G, B]).all()
            or not (G > 0).all() or len(set(G)) != 3):
        raise ValueError('Expected three distinct positive conductances and finite drop terms')
    out = x.copy()
    meta = dict(applied=False, corrected_rows=0, prefix=prefix)

    def skip(reason):
        return out, dict(meta, reason=reason)

    if not trusted_reference:
        return skip('unverified reference')
    if len(x) <= prefix:
        return skip('no post-prefix rows')
    tol = np.sqrt(np.finfo(float).eps)
    linecols, icols, vcols, _ = blocks[0]
    lines = x[:prefix, linecols]
    amp = np.max(np.abs(lines))
    if not amp:
        return skip('unexcited line currents')
    try:
        _, s, vt = np.linalg.svd(lines/amp, full_matrices=False)
    except np.linalg.LinAlgError:
        return skip('SVD failed')
    if not np.isfinite(s).all() or s[-2] < .05*s[0] or s[-1] > tol*s[-2]:
        return skip('no isolated current constraint')
    v = vt[-1]
    if not (np.all(v > 0) or np.all(v < 0)):
        return skip('inconsistent line direction')
    relative = v/v.mean()
    meta['relative'] = dict(zip(ports, relative.tolist()))
    vf = x[:, names.index('vfvd')]
    i, u = x[:prefix, icols], x[:prefix, vcols]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        possible = u[..., None]*G+vf[:prefix, None, None]*B
        feasible = (np.abs(possible-i[..., None]) <= .1*np.abs(i[..., None])) & (i[..., None] != 0)
        unique = feasible.sum(axis=2) == 1
        meta['support'] = unique.sum(axis=0).tolist()
        if not unique.any(axis=0).all():
            return skip('no unique branch reference on at least one device')
        target = possible[unique][feasible[unique]]
        measured = (i*np.repeat(relative, 2))[unique]
        scale = np.max(abs(measured))
        if not scale > 0 or not np.isfinite(scale):
            return skip('invalid amplitude scale')
        a = measured/scale
        common = float((a @ (target/scale))/(a @ a))
    factor = common*relative
    if not np.isfinite(factor).all() or np.max(abs(factor-1)) > .1:
        return skip('correction outside trust region')
    meta.update(common=common, factors=dict(zip(ports, factor.tolist())))
    if np.max(abs(factor-1)) <= 1e-10:
        return skip('unity within numerical tolerance')

    valid = (vf >= 0) & (vf == vf[0])
    device = np.repeat(factor, 2)
    with np.errstate(invalid='ignore', over='ignore'):
        for lc, ic, vc, dc in blocks:
            line, branch = x[:, lc], x[:, ic]
            voltage, bus = x[:, vc], x[:, dc, None]
            up, low = branch[:, ::2], branch[:, 1::2]
            vup, vlow = voltage[:, ::2], voltage[:, 1::2]
            corrected_line = line*factor
            adjusted = branch*device

            def bounded(error, size):
                return ((np.abs(error) <= tol*size) & np.isfinite(size)).all(axis=1)

            valid &= bounded(up-low-line, abs(up)+abs(low)+abs(line))
            valid &= bounded(vup+vlow-bus, abs(vup)+abs(vlow)+abs(bus))
            valid &= bounded(corrected_line.sum(axis=1, keepdims=True),
                             abs(corrected_line).sum(axis=1, keepdims=True))
            law = np.zeros_like(adjusted, dtype=bool)
            for g, b in zip(G, B):
                slope = voltage*g
                offset = vf[:, None]*b
                magnitude = abs(adjusted)+abs(slope)+abs(offset)
                law |= (abs(adjusted-(slope+offset)) <= tol*magnitude) & np.isfinite(magnitude)
            valid &= law.all(axis=1)
    stop = int(np.flatnonzero(~valid)[0]) if not valid.all() else len(x)
    if stop <= prefix:
        return skip('constraint failed in prefix or on first use')
    for lc, ic, _, _ in blocks:
        out[prefix:stop, lc] *= factor
        out[prefix:stop, ic] *= device
    meta.update(applied=True, corrected_rows=stop-prefix,
                reason='calibrated' if stop == len(x) else 'constraint lost')
    return out, meta
