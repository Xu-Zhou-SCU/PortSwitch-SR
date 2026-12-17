"""Optional causal relative gain correction for balanced current recordings.

Use on one continuous trajectory at a time. Each phase must have a line
current and two branch currents with a shared, stationary sensor scale.
All line currents must sum to zero. No neutral return is supported. The
common gain requires a separate trusted voltage and conductance reference.
With an independent branch law, the scale consistency mode also allows
voltage and drop deviations. It cannot identify the absolute scale.
Without a calibration the command estimates only relative phase gains.
This is separate from the switching graph.
"""
import re

import numpy as np


def _phases(names):
    if not all(isinstance(k, str) for k in names) or len(set(names)) != len(names):
        raise ValueError("Expected distinct signal names")
    ports = sorted(k[:-5] for k in names if re.fullmatch(r'io[1-9][1-9]_prev', k))
    ids = ''.join(k[2:] for k in ports)
    if len(ports) < 3 or len(set(ids)) != len(ids):
        raise ValueError("Expected at least three disjoint ioAB line ports")
    lags = {s[s.index('_prev'):] for s in names if s.startswith(('io', 'ice')) and '_prev' in s}
    if lags != {'_prev'} | {f'_prev{j}' for j in range(2, len(lags)+1)}:
        raise ValueError("Require contiguous completed current histories")
    slots = {k: i for i, k in enumerate(names) if k.startswith(('io', 'ice'))}
    used = set()
    triplets = []
    for suffix in sorted(lags):
        indices = []
        for line in ports:
            signals = [line, 'ice'+line[2], 'ice'+line[3]]
            try:
                indices.append([slots[k+suffix] for k in signals])
            except KeyError as exc:
                raise ValueError(f"Missing phase current {exc.args[0]}") from exc
            used.update(indices[-1])
        triplets.append(np.asarray(indices))
    if used != set(slots.values()):
        raise ValueError("Unassigned current channels")
    return ports, triplets


def correct_relative_gain(X, names, *, prefix=256):
    """Return a copy and metadata. No labels, group IDs or gains are inputs.

    Estimate the positive right null direction of the prefix line currents.
    After calibration, check both Kirchhoff identities at every lag before
    applying a correction. At the first inconsistent row, return to the
    measured currents for that row and the remainder of this trajectory.
    No decision uses later rows. Preserve the original prefix and signs of zero.
    """
    x = np.asarray(X, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(names) or not np.isfinite(x).all():
        raise ValueError("Expected a finite rows-by-signals matrix")
    ports, lags = _phases(names)
    if type(prefix) is not int or prefix < len(ports):
        raise ValueError("Prefix must contain at least one row per line port")
    out = x.copy()
    report = dict(prefix=prefix, applied=False, corrected_rows=0)

    def skip(reason):
        return out, dict(report, reason=reason)

    if len(x) <= prefix:
        return skip("no post-calibration rows")
    lines = x[:prefix, lags[0][:, 0]]
    scale = np.max(abs(lines))
    if not scale:
        return skip("no excitation")
    try:
        _, singular, vt = np.linalg.svd(lines/scale, full_matrices=False)
    except np.linalg.LinAlgError:
        return skip("decomposition failed")
    if not np.isfinite(singular).all() or singular[-2] < .05*singular[0]:
        return skip("insufficient excitation")
    tolerance = np.sqrt(np.finfo(np.float64).eps)
    if singular[-1] > tolerance*singular[-2]:
        return skip("no isolated high-precision current constraint")
    v = vt[-1]
    if not (np.all(v > 0) or np.all(v < 0)):
        return skip("inconsistent reference directions")
    factors = v / v.mean()
    change = np.max(abs(factors-1.))
    if change > .1:
        return skip("relative correction outside range")
    if change <= 1e-10:
        return skip("unity within numerical tolerance")

    valid = np.ones(len(x), dtype=bool)
    # ioAB = iceA - iceB is independent of the relative line-current fit.
    # Reject mismatched sensors, drift and poor numerical precision.
    with np.errstate(over='ignore', invalid='ignore'):
        for indices in lags:
            measured, upper, lower = (x[:, col] for col in indices.T)
            diff = abs(upper-lower-measured)
            bound = tolerance*(abs(upper)+abs(lower)+abs(measured))
            line = measured*factors
            residual = abs(line.sum(axis=1))
            limit = tolerance*abs(line).sum(axis=1)
            valid &= np.all((diff <= bound) & np.isfinite(bound), axis=1)
            valid &= (residual <= limit) & np.isfinite(limit)
            valid &= np.isfinite(upper*factors).all(axis=1) & np.isfinite(lower*factors).all(axis=1)
    stop = int(np.flatnonzero(~valid)[0]) if not valid.all() else len(x)
    if stop <= prefix:
        return skip("current constraint failed during calibration or at first use")
    for indices in lags:
        for column in indices.T:
            out[prefix:stop, column] *= factors
    report.update(applied=True, corrected_rows=stop-prefix,
                  factors=dict(zip(ports, factors.tolist())),
                  reason="constraint lost" if stop < len(x) else "calibrated")
    return out, report


def evaluate_balance(model, data, *, prefix=256, trusted_reference=None, scale_law=None):
    """Compare the optional adjustment in both modes. Reset for each trajectory."""
    from dataclasses import replace

    from .audit import _group_rows, compare_x
    from .physics import predict, recursive_predictions

    if model['inputs'] != data.names or model['channels'] != data.channels:
        raise ValueError("Model and trace must have identical ordered columns")
    if scale_law is not None:
        if trusted_reference is not None:
            raise ValueError("Supply only one calibration mode")
        if not isinstance(scale_law, dict) or not {'G', 'B'} <= scale_law.keys():
            raise ValueError("Expected a branch law with G and B")
        from .scale_consistency import reconcile_scales
    if trusted_reference is not None:
        from .absolute_gain import correct_absolute_gain
        if not isinstance(trusted_reference, dict) or not {'G', 'B'} <= trusted_reference.keys():
            raise ValueError("Expected trusted branch coefficients G and B")
    corrected = np.empty_like(data.X, dtype=np.float64)
    groups = {}
    for name, rows in _group_rows(data.group, len(data.X)):
        if not np.all(np.diff(rows) == 1):
            raise ValueError("Each group must be one contiguous trajectory")
        if scale_law is not None:
            corrected[rows], groups[name] = reconcile_scales(
                data.X[rows], data.names, scale_law['G'], scale_law['B'],
                trusted_law=True, prefix=prefix)
        elif trusted_reference is None:
            corrected[rows], groups[name] = correct_relative_gain(
                data.X[rows], data.names, prefix=prefix)
        else:
            corrected[rows], groups[name] = correct_absolute_gain(
                data.X[rows], data.names, trusted_reference['G'], trusted_reference['B'],
                trusted_reference=True, prefix=prefix)
    result = dict(calibration=groups)
    changed = replace(data, X=corrected)
    for mode, infer in [('one_step', lambda m, d: predict(m, d.X)),
                        ('feedback', recursive_predictions)]:
        prior, current = infer(model, data), infer(model, changed)
        stats = compare_x(data.y, prior, current, data.channels, data.group)
        stats.update(baseline_s_errors=int(np.count_nonzero(prior != data.y)),
                     s_errors=int(np.count_nonzero(current != data.y)),
                     s_fixed=int(np.count_nonzero((prior != data.y) & (current == data.y))),
                     s_regressed=int(np.count_nonzero((prior == data.y) & (current != data.y))))
        result[mode] = stats
    return result


def main(argv=None):
    import argparse
    from hashlib import sha256
    import io
    import json
    from pathlib import Path

    from .physics import Trace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('development', type=Path)
    parser.add_argument('--prefix', type=int, default=256)
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument('--scale-law', type=Path,
                             help='G/B JSON for relative current and drop calibration against voltage.')
    calibration.add_argument('--trusted-reference', type=Path,
                        help='JSON with independent G/B calibration. Requires trusted voltage and drop.')
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args(argv)
    if options.out.exists():
        raise FileExistsError(options.out)
    raw = options.model.read_bytes()
    source = options.development.read_bytes()
    calibration_file = options.trusted_reference or options.scale_law
    ref = calibration_file.read_bytes() if calibration_file else None
    reference = json.loads(ref) if ref is not None else None
    if ref is not None and not isinstance(reference, dict):
        parser.error('Expected a calibration object')
    inputs = {'scale_law' if options.scale_law else 'trusted_reference': reference}
    result = evaluate_balance(json.loads(raw), Trace.read(io.BytesIO(source)),
                              prefix=options.prefix, **inputs)
    scope = 'relative_current_gain_experiment'
    if ref is not None:
        result['reference_sha256'] = sha256(ref).hexdigest()
        scope = ('scale_consistency_experiment' if options.scale_law
                 else 'voltage_referenced_current_gain_experiment')
    result.update(scope=scope,
                  model_sha256=sha256(raw).hexdigest(), data_sha256=sha256(source).hexdigest())
    with options.out.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
