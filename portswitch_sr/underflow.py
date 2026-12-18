"""Optional reconstruction of weak currents lost to binary16 storage."""
import re

import numpy as np

from .physics import op


def validate_underflow(mode):
    if mode not in ('off', 'leakage', 'midpoint', 'affine', 'polarity', 'paired',
                    'series', 'series_wide', 'series_trend'):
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


def _opposite(name, env, train, valid, eps, support):
    """Identify a unique oppositely oriented series current from both lags."""
    def compatible(other, mask):
        for suffix in ('', '2'):
            a, b = env[name+suffix][mask], env[other+suffix][mask]
            if not len(a) or (abs(a) > eps).sum() < (support if mask is train else 1):
                return False
            if np.max(abs(a+b)) > 128*np.finfo(float).eps*np.max(abs(a)):
                return False
        return True

    if name+'2' not in env:
        return
    matches = [k for k in env if re.fullmatch(r'ice[0-9]+_prev', k)
               and k != name and k+'2' in env and compatible(k, train)]
    if len(matches) == 1 and compatible(matches[0], valid):
        return matches[0]


def _series_guard(e, u, other, mode):
    # Both currents rounded to zero with opposite signs. Require the
    # blocking partner to support continuing reverse conduction.
    v = 'vce'+other[3:]
    mate = other+'2' if e.endswith('prev2') else other
    voltage = 'vce'+mate[3:]
    threshold = op('mul', 2., 'vfvd') if mode == 'series_wide' else 'vfvd'
    use = op('and', op('pos', 'vfvd'), op('not', op('gt', u, op('sub', 0., 'vfvd'))))
    for condition in (op('signbit', e), op('not', op('pos', op('abs', e))),
                      op('not', op('signbit', mate)), op('not', op('pos', op('abs', mate))),
                      op('gt', voltage, threshold)):
        use = op('and', use, condition)
    if mode == 'series_trend':
        # Use only completed histories. Withhold recovery if the next
        # projected sample reaches the release boundary.
        ahead = op('add', v, op('sub', v, v+'2'))
        use = op('and', use, op('and', op('gt', v, 'vfvd'), op('gt', ahead, 'vfvd')))
    return use


def protect(model, env, train, valid, eps, support, mode, *, overrides=None, zero_guard='off'):
    """Compile a conditional history correction into a portable scalar graph.

    The caller must know that exact zeros can represent rounded currents.
    All nonzero measurements, gates, state memory and voltages pass through.
    No use of present electrical solutions or target states.
    """
    from .zero_guard import validate_zero, rewrite_zero
    validate_underflow(mode)
    validate_zero(zero_guard, mode)
    report = dict(mode=mode, slopes={})
    if mode == 'off' or eps <= 0 or 'vfvd' not in env:
        return model, report
    series = mode.startswith('series')
    if series:
        report['series'] = {}
    affine = series or mode in ('affine', 'paired')
    signed = series or mode in ('polarity', 'paired')
    if affine:
        report['shifts'] = {}
    if signed:
        report['signed'] = []
    prior = model.get('bindings', ())
    taken = set(model['inputs']) | set(model['channels']) | {name for name, _ in prior}
    prefix, aliases = [], {}

    def recover(e, u):
        if overrides and e in overrides:
            return overrides[e]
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
        if series and e.endswith(('_prev', '_prev2')):
            name = e.removesuffix('2')
            other = _opposite(name, env, train, valid, eps, support)
            if other and all(key in model['inputs'] for key in
                             (other, other+'2', 'vce'+other[3:], 'vce'+other[3:]+'2')):
                from .physics import evaluate
                trigger = _series_guard(e, u, other, mode)
                if not evaluate(trigger, env).any():
                    expr = op('where', trigger, -2.**-26, expr)
                    report['series'][e] = other
        return expr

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
        expr = recover(e, u)
        if expr == e:
            return e
        if zero_guard != 'off':
            expr = rewrite_zero(expr, model['inputs'], zero_guard)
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
