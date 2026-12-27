"""Experimental one-step port residual after an observed gate change."""
import numpy as np

from .mirror import augment, reversal
from .port_balance import observe
from .port_law import _fields, _memory, _reverse, predict

METHODS = ('edge', 'guard', 'soft', 'bounded')


def checked(model):
    cfg = model.get('edge')
    version = 'port-law-v6'
    if 'resolution' in model:
        from .port_resolution import METHODS as resolutions, slopes
        if (model['resolution'] not in resolutions or not isinstance(cfg, dict)
                or cfg.get('method') != 'guard'):
            raise ValueError("Invalid measurement observer")
        slopes(model)
        version = 'port-law-v7'
    if (model.get('schema') != version or not isinstance(cfg, dict)
            or set(cfg) != {'method', 'gain', 'paired_samples'}
            or cfg['method'] not in METHODS
            or type(cfg['gain']) not in (float, int) or not -1 <= cfg['gain'] <= 1
            or type(cfg['paired_samples']) is not int or cfg['paired_samples'] < 0
            or cfg['paired_samples'] % 2 or (cfg['paired_samples'] < 64 and cfg['gain'])
            or model.get('boundary', {}).get('mode') != 'joint'):
        raise ValueError("Invalid edge residual")
    return cfg


def _offset(method, signal, i, u, b, raw, shunt, radius, margin, eligible, edge):
    """Use the completed lag only. The offset never updates the observer state."""
    delta = np.zeros_like(i)
    delta[1:] = i[1:] - b*u[1:] - raw[:-1]
    valid = (edge & eligible & (shunt == 0) & np.r_[False, shunt[:-1] == 0]
             & (abs(delta) <= .001*signal))
    if method == 'guard':
        valid &= margin > radius
    values = np.where(valid, delta, 0.)
    if method == 'soft':
        values[valid] *= margin[valid]/(margin[valid]+radius[valid])
    if method == 'bounded':
        values[valid] *= np.maximum(0., 1.-radius[valid]/margin[valid])
    return values


def adjustment(model, i, u, b, raw, shunt, radius, v, vf, gates, last, *, error=None):
    cfg = checked(model)
    offset = _offset(cfg['method'], model['signal'], i, u, b, raw, shunt,
                     radius, *_reverse(v, vf, gates, last))
    if error is not None:
        offset = np.copysign(np.maximum(0., abs(offset)-error), offset)
    return cfg['gain']*offset


def _examples(m, x, flip, method):
    rails, v, i, vf, gate, last = _fields(x, m['names'], len(flip))
    i, u, radius, _ = observe(m, x, rails, v, i, flip)
    _, diag = predict(m, x, m['step'], diagnostics=True)
    law = np.asarray(m['law'])
    raw, g = _memory(i, u, law, m['scale'], m['signal'], last, radius, smooth=True)
    z = _offset(method, m['signal'], i, u, law[0], raw, g, radius,
                *_reverse(v, vf, gate, last))
    target = i[1:] - law[0]*u[1:] - diag['memory'][:-1]
    ok = ((np.maximum.accumulate(g)[1:] == 0) & (abs(target) <= .001*m['signal'])
          & (z[:-1] != 0))
    return np.flatnonzero(ok), np.column_stack((z[:-1][ok], target[ok]))


def calibrate(model, data, method):
    """Estimate a single odd response from whole paired training trajectories."""
    if (method not in METHODS or model.get('schema') != 'port-law-v5'
            or model.get('boundary', {}).get('mode') != 'joint' or 'edge' in model):
        raise ValueError("Expected a joint paired fit and a supported edge method")
    paired = augment(data, model['symmetries'])
    flip = reversal(data.names, data.channels, model['symmetries'])[2]
    count = len(np.unique(data.group))
    records = []
    for group in range(count):
        (a, direct), (b, reverse) = [
            _examples(model, paired.X[paired.group == j], flip, method)
            for j in (group, group+count)]
        if not np.array_equal(a, b) or not np.array_equal(direct, -reverse):
            raise ValueError("Unpaired edge samples")
        records.extend((direct, reverse))
    z, y = np.vstack(records).T
    gain = 0.
    if len(z) >= 64 and z@z > 0:
        gain = round(float(np.clip((z@y)/(z@z), -1., 1.)), 10)
    cfg = dict(method=method, gain=gain, paired_samples=len(z))
    result = dict(model, schema='port-law-v6', edge=cfg)
    checked(result)
    return result
