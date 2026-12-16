"""Blocking-veto candidates inferred from rail identities and switching edges."""
import numpy as np

from .guard import _mask
from .open_path import _and, _identities, _u
from .physics import evaluate, op
from .response import _linear, _pairs


def _veto(env, y, group, train, valid, path, port, eps, support, mode):
    j, k, m, _, _, rail, other = path
    g = f'G{j}'
    if g+'_prev' not in env:
        return
    domain = _and(op('pos', g), op('not', op('pos', g+'_prev')),
                  op('not', op('pos', f'G{k}')), op('pos', f'G{m}'),
                  op('gt', op('abs', port), eps))
    active = _mask(domain, env, train.shape)
    on = y[:, k-1]
    if int((active & train & on).sum()) < support or not (active & valid & on).any():
        return

    def reverse(side):
        # Only the calibration response uses the next row. No post-switch
        # measurement or direction flag is available at inference.
        rows = _pairs(active & ~on & y[:, j-1], side, group)
        return rows[env[_u(j)][rows+1] < -env['vfvd'][rows]]

    rows, check = reverse(train), reverse(valid)
    if not len(check):
        return
    inputs = [port, op('sub', port, port+'2'), rail, other]
    features = [evaluate(v, env) for v in inputs]
    voltage = env[_u(k)]
    fit = _linear(features, voltage, rows, support)
    if fit is None:
        return
    beta, rmse, condition = fit
    terms = [op('mul', b, x) for b, x in zip(beta, inputs)]
    prediction = op('add', op('add', *terms[:2]), op('add', *terms[2:]))
    maximum = float(np.max(abs(evaluate(prediction, env)[rows]-voltage[rows+1])))
    margin = maximum if mode == 'maximum' else 2*rmse
    if not np.isfinite(margin):
        return
    limits = [(float(v[rows].min()), float(v[rows].max())) for v in features]
    inside = [_and(op('gt', x, lo), op('gt', hi, x))
              for x, (lo, hi) in zip(inputs, limits)]
    veto = _and(domain, *inside, op('gt', op('add', prediction, 'vfvd'), margin))
    chosen = _mask(veto, env, train.shape)
    # Audit all events, including paths with a different incoming direction.
    if (np.any(chosen & (train | valid) & on) or int((chosen & train).sum()) < support
            or not (chosen & valid).any()):
        return
    return 0, veto, dict(kind='path_response', mode=mode, path=list(path),
                         coefficients=beta, limits=limits, condition=condition,
                         voltage_rmse=rmse, max_residual=maximum, margin=margin,
                         fit_pairs=len(rows), check_pairs=len(check),
                         fit_off=int((chosen & train).sum()), check_off=int((chosen & valid).sum()))


def path_responses(env, train, valid, group, y, port, rails, eps, support, mode):
    """Abstain if several physical paths identify the same target."""
    by_target = {}
    for path in _identities(env, y.shape[1], rails, train, valid):
        by_target.setdefault(path[1], []).append(path)
    for k, paths in by_target.items():
        if len(paths) == 1:
            test = _veto(env, y, group, train, valid, paths[0], port, eps, support, mode)
            if test is not None:
                yield k, test
