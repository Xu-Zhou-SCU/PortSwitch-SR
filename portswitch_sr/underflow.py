"""Optional reconstruction of positive OFF leakage lost to binary16 storage."""
import re

import numpy as np

from .physics import op


def validate_underflow(mode):
    if mode not in ('off', 'leakage', 'midpoint'):
        raise ValueError("Unknown x_underflow mode")


def _slope(u, i, vf, train, valid, eps, support):
    # Fit a positive conductance on weak currents beyond the forward drop.
    # Reserve validation rows to reject unstable laws. A measured zero
    # inside the proposed domain would change nominal inputs, so abstain.
    domain = (u > 2*vf) & (abs(i) < eps)
    fit = train & domain
    check = valid & domain
    if fit.sum() < support or not check.any():
        return
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        g = float(np.median(i[fit]/u[fit]))
        if not 0 < g < np.inf or np.any(domain & (i == 0)):
            return
        samples = fit | check
        if not np.allclose(u[samples]*g, i[samples], rtol=1e-4, atol=0.):
            return
    return g


def protect(model, env, train, valid, eps, support, mode):
    """Compile a conditional history correction into a portable scalar graph.

    The caller must know that exact zeros can represent rounded currents.
    All nonzero measurements, gates, state memory and voltages pass through.
    No use of present electrical solutions or target states.
    """
    validate_underflow(mode)
    report = dict(mode=mode, slopes={})
    if mode == 'off' or eps <= 0 or 'vfvd' not in env:
        return model, report
    prior = model.get('bindings', ())
    taken = set(model['inputs']) | set(model['channels']) | {name for name, _ in prior}
    prefix, aliases = [], {}

    def rewrite(e):
        if isinstance(e, (list, tuple)):
            return op(e[0], *(rewrite(x) for x in e[1:]))
        if not isinstance(e, str) or not re.fullmatch(r'ice\d+_prev\d*', e):
            return e
        if e in aliases:
            return aliases[e]
        aliases[e] = e
        u = 'vce'+e[3:]
        if u not in env:
            return e
        g = _slope(env[u], env[e], env['vfvd'], train, valid, eps, support)
        if g is None:
            return e
        est = op('mul', g, u)
        missing = op('not', op('pos', op('abs', e)))
        weak = op('not', op('gt', est, 2.**-25))
        blocking = op('gt', u, op('mul', 2., 'vfvd'))
        use = op('and', missing, op('and', weak, blocking))
        key = 'recovered_'+e
        while key in taken:
            key += '_'
        taken.add(key)
        prefix.append((key, op('where', use, est if mode == 'leakage' else 2.**-26, e)))
        aliases[e] = key
        report['slopes'][e] = g
        return key

    bindings = [(k, rewrite(expr)) for k, expr in prior]
    rules = [rewrite(expr) for expr in model['rules']]
    if not prefix:
        return model, report
    return dict(model, format='portswitch-sr/2', bindings=prefix+bindings, rules=rules), report
