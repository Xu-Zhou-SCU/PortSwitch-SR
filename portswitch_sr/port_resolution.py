"""Causal current and voltage consistency for a paired split-bus observer."""
import numpy as np

LOCAL = ('instant', 'local', 'rms')
MODES = (*LOCAL, 'deferred')
METHODS = ('sign', 'spread', 'forward', 'reciprocal', *MODES)


def attach(model, mode):
    """Retain the paired edge fit, with no additional learned coefficients."""
    from .port_edge import checked
    if (mode not in METHODS or model.get('schema') != 'port-law-v6'
            or checked(model)['method'] != 'guard'):
        raise ValueError("Expected a fitted guard and a supported resolution method")
    result = dict(model, schema='port-law-v7', resolution=mode)
    checked(result)
    return result


def slopes(model):
    table = np.asarray(model['slopes'], dtype=float)
    passive = np.asarray(model['passive'])
    n = len(model['channels'])
    if (table.shape != (n, 3) or passive.shape != (n,) or passive.dtype.kind != 'b'
            or not np.isfinite(table).all() or (table[:, :2] <= 0).any()
            or (table[~passive, 2] <= 0).any()):
        raise ValueError("Invalid branch conductance for dual reconstruction")
    return table, passive


def _device(table, passive, x, vf, last, inverse):
    """Use the off slope at both knees. Passive diodes have a shifted origin."""
    off = table[:, 0]
    f = vf[:, None]
    knee = f*off if inverse else f
    lower = np.where(passive, 0., -knee) if inverse else -knee
    state = np.where(x < lower, 1, np.where((last == 1) & (x > knee), 2, 0))
    g = table[np.arange(len(off)), state]
    offset = f*np.where(passive, g, np.where(state == 1, g-off, off-g))
    return (x-offset)/g if inverse else g*x+offset


def resolve(model, rails, voltage, current, vf, last, flip, branch, dual, rho, u, radius):
    """Compare relative loop disagreement and KCL disagreement on the prefix.

    Use a complementary measurement only if its disagreement is smaller
    than second order in the other. These are empirical error scales.
    """
    mode = model['resolution']
    weights = model['balance']['weights']
    i = .5*(current+dual)
    if mode == 'sign':
        return i, u, radius, branch, voltage, None
    scale = np.zeros_like(i)
    for j, k, w in weights:
        scale += abs(w)*(abs(branch[:, j])+abs(branch[:, k]))
    scale += abs(current)
    discrepancy = abs(current-dual)/np.maximum(scale, .001*model['signal'])
    eta = np.maximum.accumulate(discrepancy)
    ri = .5*abs(current-dual) if mode in LOCAL else .5*scale*eta
    eps = np.finfo(float).eps
    if mode in ('forward', 'reciprocal', *MODES):
        table, passive = slopes(model)
        forward = eta*eta > np.maximum(rho, eps)
        if forward.any():
            alt = _device(table, passive, voltage[forward], vf[forward], last[forward], False)
            i[forward] = sum(w*(alt[:, j]-alt[:, k]) for j, k, w in weights)
            ri[forward] = .5*scale[forward]*rho[forward]
        inverse = rho*rho > np.maximum(eta, eps)
        if mode in ('reciprocal', *MODES) and inverse.any():
            v = _device(table, passive, branch[inverse], vf[inverse], last[inverse], True)
            voltage = voltage.copy()
            voltage[inverse] = v
            j, k = model['balance']['pair']
            p, q = flip[k], flip[j]
            up, un = v[:, j]-v[:, k], v[:, p]-v[:, q]
            a, b = abs(v[:, j])+abs(v[:, k]), abs(v[:, p])+abs(v[:, q])
            u[inverse] = np.where(a < b, up, np.where(a > b, un, .5*(up+un)))
            er = eta[inverse]
            radius[inverse] = er*(2*np.minimum(a, b)+er*abs(rails[inverse]).sum(axis=1))
    return i, u, radius, branch, voltage, ri


def uncertainty(ri, radius, law, mode=None):
    """Propagate two measured lag scales into the one-step innovation."""
    def previous(x):
        return np.r_[x[0], x[:-1]]
    b, a, c, d, e = abs(law)
    if mode == 'instant':
        return ri+b*radius
    if mode == 'rms':
        rh = ((a*ri)**2+(c*radius)**2)+((d*previous(ri))**2+(e*previous(radius))**2)
        return np.sqrt((ri**2+(b*radius)**2)+previous(rh))
    rh = (a*ri+c*radius)+(d*previous(ri)+e*previous(radius))
    return ri+b*radius+previous(rh)
