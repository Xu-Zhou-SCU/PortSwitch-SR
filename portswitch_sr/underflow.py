"""Optional reconstruction of weak currents lost to binary16 storage."""
import re

import numpy as np

from .physics import op


def validate_underflow(mode):
    if mode not in ('off', 'leakage', 'midpoint', 'affine', 'polarity', 'paired'):
        raise ValueError("Unknown x_underflow mode")


def _slope(u, i, vf, train, valid, eps, support, shift=0):
    # Fit a positive conductance on weak currents beyond the forward drop.
    # Reserve validation rows to reject unstable laws. A measured zero
    # inside the proposed domain would change nominal inputs, so abstain.
    domain = (u > 2*vf) & (abs(i) < eps)
    fit = train & domain
    check = valid & domain
    if fit.sum() < support or not check.any():
        return
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        if shift:
            u = u + shift*vf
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
    affine = mode in ('affine', 'paired')
    signed = mode in ('polarity', 'paired')
    if affine:
        report['shifts'] = {}
    if signed:
        report['signed'] = []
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
        # The voltage window always uses measured voltage. Only the fitted
        # current law may shift by one forward drop in either direction.
        expr = e
        missing = op('not', op('pos', op('abs', e)))
        for shift in ((0, 1, -1) if affine else (0,)):
            g = _slope(env[u], env[e], env['vfvd'], train, valid, eps, support, shift)
            if g is None:
                continue
            voltage = op('add' if shift > 0 else 'sub', u, 'vfvd') if shift else u
            est = op('mul', g, voltage)
            weak = op('not', op('gt', est, 2.**-25))
            blocking = op('gt', u, op('mul', 2., 'vfvd'))
            use = op('and', missing, op('and', weak, blocking))
            if signed:
                use = op('and', use, op('not', op('signbit', e)))
            expr = op('where', use, 2.**-26 if mode == 'midpoint' else est, e)
            report['slopes'][e] = g
            if affine:
                report['shifts'][e] = shift
            break
        if signed:
            # For zero forward drop, two matching negative signs remain
            # directional evidence even when the magnitudes round to zero.
            # Never reinterpret a signed zero seen during calibration.
            conflict = ((env[e] == 0) & np.signbit(env[e]) &
                        np.signbit(env[u]) & (env['vfvd'] == 0))
            if not conflict.any():
                ideal = op('not', op('pos', op('abs', 'vfvd')))
                reverse = op('and', op('signbit', e), op('signbit', u))
                use = op('and', missing, op('and', ideal, reverse))
                expr = op('where', use, -2.**-26, expr)
                report['signed'].append(e)
        if expr == e:
            return e
        key = 'recovered_'+e
        while key in taken:
            key += '_'
        taken.add(key)
        prefix.append((key, expr))
        aliases[e] = key
        return key

    bindings = [(k, rewrite(expr)) for k, expr in prior]
    rules = [rewrite(expr) for expr in model['rules']]
    if not prefix:
        return model, report
    return dict(model, format='portswitch-sr/2', bindings=prefix+bindings, rules=rules), report
