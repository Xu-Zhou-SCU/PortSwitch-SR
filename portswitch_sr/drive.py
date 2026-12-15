"""An optional current-to-voltage scale for weak, newly driven branches."""
import re
import numpy as np

from .guard import _blocked, _mask
from .physics import depth, op


def validate_drive(mode):
    if mode not in ('off', 'level', 'trend', 'supported'):
        raise ValueError('Unknown x_drive mode')


def drive_scale(expr, channel, env, y, train, valid, *, mode, support, eps_i, eps_u, max_depth):
    """Test a forward-drop comparison using the effective slope of a loaded path."""
    validate_drive(mode)
    g, i, u = f'G{channel}', f'ice{channel}_prev', f'vce{channel}_prev'
    ports = [k for k in env if re.fullmatch(r'io\d*_prev', k)]
    if (mode == 'off' or not ports or eps_i <= 0
            or any(k not in env for k in (g, g+'_prev', i, u, 'vfvd'))
            or (mode != 'level' and i+'2' not in env)):
        return expr, []
    # Estimate a resistance in matching port units from completed samples only.
    strong = train & (env[g+'_prev'] > 0) & (env[i] > eps_i) & (env[u] > env['vfvd'] + eps_u)
    if int(strong.sum()) < support:
        return expr, []
    slope = float(np.median((env[u][strong] - env['vfvd'][strong]) / env[i][strong]))
    if not np.isfinite(slope) or slope <= 0:
        return expr, []
    loaded = op('not', _blocked([op('gt', op('abs', key), eps_i) for key in ports]))
    weak = op('not', op('gt', op('abs', i), eps_i))
    context = op('and', op('pos', g), op('and', weak, loaded))
    estimate = i if mode == 'level' else op('add', i, op('sub', i, i+'2'))
    bound = op('add', 'vfvd', eps_u) if eps_u else 'vfvd'
    evidence = op('gt', op('mul', slope, op('abs', estimate)), bound)
    add = op('and', context, evidence)
    mask = _mask(add, env, y.shape)
    fit, check = train & mask, valid & mask
    minimum = support if mode == 'supported' else 2
    if int(fit.sum()) < minimum or not check.any() or np.any((fit | check) & ~y):
        return expr, []
    rule = op('or', expr, add)
    if depth(rule) > max_depth:
        return expr, []
    off = ~_mask(expr, env, y.shape)
    return rule, [dict(kind='drive', mode=mode, slope=slope, slope_labels=int(strong.sum()),
                       fit_labels=int(fit.sum()), check_labels=int(check.sum()),
                       fit_gain=int((fit & off).sum()), validation_gain=int((check & off).sum()))]
