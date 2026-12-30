"""Causal current and voltage consistency for a paired split-bus observer."""
import numpy as np

LOCAL = ('instant', 'local', 'rms')
MODES = (*LOCAL, 'deferred')
ROBUST = ('bracket', 'winsor', 'biweight', 'cauchy')
JOINT = ('transport', 'triple', 'consensus', 'hybrid', *ROBUST)
SIGNED = ('transport', 'hybrid')
SHUNT = ('project', 'damp', 'envelope', 'variance')
TRUST = ('trust_linear', 'trust_square', 'trust_ratio', 'trust_joint')
PAIRED = ('pair_mean', 'pair_power', 'pair_kcl', 'pair_clip')
DUAL = ('dual_min', 'dual_gate', 'dual_joint', 'dual_state')
ORBIT = ('orbit_fixed', 'orbit_flow', 'orbit_clear', 'orbit_ratio')
RAIL = ('rail_joint', 'rail_odd', 'rail_even', 'rail_concord')
BUDGET = (*RAIL, 'budget_lag', 'budget_pair', 'budget_span')
BAND = (*BUDGET, 'band_move', 'band_inner', 'band_overlap', 'band_dual')
# All of these require evidence from the last driven pair. The dual-only
# band uses agreement of the two measurement paths without a gate predicate.
SUPPORTED = (*ORBIT, *BUDGET, 'band_move', 'band_inner', 'band_overlap')
LAG = ('budget_clip', *TRUST, *PAIRED, *DUAL, *ORBIT, *BAND, 'lag_equal', 'lag_center', 'lag_budget', 'lag_joint')
METHODS = ('sign', 'spread', 'forward', 'reciprocal', *MODES, *JOINT, *SHUNT, *LAG)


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


def _paired_measurements(mode, table, passive, v, branch, vf, last, rho, eta):
    """Project compatible readings onto a shared affine branch segment.

    At a knee, keep the raw pair if the measured quantities select different
    sides. A zero reading is left untouched, including its sign bit.
    """
    f = vf[:, None]
    off = table[:, 0]
    knee = f*off
    voltage_state = np.where(v < -f, 1, np.where((last == 1) & (v > f), 2, 0))
    low = np.where(passive, 0., -knee)
    current_state = np.where(branch < low, 1, np.where((last == 1) & (branch > knee), 2, 0))
    same = (voltage_state == current_state) & (v != 0.) & (branch != 0.)
    g = table[np.arange(len(off)), voltage_state]
    target = _device(table, passive, branch, vf, last, True)
    if mode == 'pair_mean':
        weight = .5
    else:
        # Relative voltage and current errors in the same voltage units.
        sv = rho[:, None]*abs(v)
        si = eta[:, None]*abs(branch)/g
        peak = np.maximum(sv, si)
        rv = np.divide(sv, peak, out=np.zeros_like(sv), where=peak > 0.)
        ri = np.divide(si, peak, out=np.zeros_like(si), where=peak > 0.)
        weight = np.divide(rv*rv, rv*rv+ri*ri, out=np.zeros_like(rv), where=peak > 0.)
    projected = np.where(same, v+weight*(target-v), v)
    if mode in ('pair_kcl', 'pair_clip'):
        current = np.where(same, branch+g*(projected-target), branch)
    else:
        current = branch
    return projected, current


def _orbit_support(mode, flip, last, v, branch, off, vf, radius, eta):
    """Check the completed sample, without making a decision for the next gate.

    A gate pattern fixed by reflection can still have an open current path.
    Look for a driven pair on opposite sides of the conduction knees. Both
    senses of a pair are visited, so exchanging its terminals has no effect.
    """
    fixed = np.all(last == last[:, flip], axis=1) & np.any(last != 0., axis=1)
    if mode == 'orbit_fixed':
        return fixed
    drop = vf[:, None]
    knee = drop*off
    if mode == 'orbit_clear':
        drop = drop+radius[:, None]
        knee = knee+eta[:, None]*abs(branch)
    positive = (last != 0.) & (v > drop) & (branch > knee)
    negative = (last != 0.) & (v < -drop) & (branch < -knee)
    return fixed & np.any(positive & negative[:, flip], axis=1)


def _voltage_band(mode, shift, radius):
    """Update the center and radius once for a displacement inside the band.

    The largest symmetric interval about the new center contained in the
    original interval has radius r - |shift|. Intersecting the original and
    translated intervals instead moves the center by half the displacement.
    """
    if mode == 'band_move':
        return shift, radius
    if mode in ('band_overlap', 'band_dual'):
        shift = .5*shift
    return shift, np.maximum(0., radius-abs(shift))


def _common_displacement(mode, first, second, radius, u, i, half):
    """Take only a displacement supported by both paths in port coordinates.

    Keep raw branch voltages for the rail reconstruction and state solver.
    The ratio-preserving option scales both port quantities together inside
    the original current bracket, without dividing by a zero port voltage.
    """
    small = np.minimum(abs(first), abs(second))
    agree = ((first > 0.) & (second > 0.)) | ((first < 0.) & (second < 0.))
    if mode == 'dual_gate':
        agree &= np.maximum(abs(first), abs(second)) <= radius
    limit = np.minimum(radius, .5*abs(u))
    shift = np.where(agree, np.copysign(np.minimum(small, limit), first), 0.)
    if mode != 'dual_state':
        return shift, np.zeros_like(shift)
    fraction = np.divide(shift, u, out=np.zeros_like(shift), where=u != 0.)
    # Both limits are fractions <= 1/2. Avoid overflow at a small current.
    bound = np.divide(np.minimum(half, abs(i)), abs(i),
                      out=np.zeros_like(shift), where=i != 0.)
    ratio = np.clip(fraction, -bound, bound)
    return ratio*u, ratio*i


def _limited(mode, delta, half):
    """Odd correction bounded by one third of the current half-spread."""
    distance = np.abs(delta)
    inside = distance < half
    if mode == 'winsor':
        return np.clip(delta, -half, half)/3.
    if mode == 'bracket':
        return np.where(inside, delta/3., 0.)
    # Ratios stay in [0, 1], including when observations coincide.
    scale = np.maximum(distance, half)
    ratio = np.divide(np.minimum(distance, half), scale,
                      out=np.zeros_like(scale), where=scale > 0.)
    square = ratio*ratio
    if mode == 'biweight':
        taper = 1.-square
        return np.where(inside, (delta/3.)*(taper*taper), 0.)
    if mode == 'cauchy':
        weight = np.where(inside, 1., square)/(1.+square)
        return (delta/3.)*weight
    raise ValueError("Unknown bounded current estimator")


def _rail_update(mode, ep, en, cost, top_cost, bottom_cost, u, radius):
    """Fuse completed loop residuals in reflection-even and odd coordinates.

    The even part shifts both rails without entering current history.
    A differential shift consumes part of the port voltage interval and
    enters the same recurrence as the lower-cancellation path voltage.
    """
    if mode == 'rail_concord':
        # Remove the part that either path alone would contradict.
        common = np.copysign(np.minimum(abs(ep), abs(en)), ep)
        alike = (ep > 0.) == (en > 0.)
        even = np.where(alike, .5*common, 0.)
        odd = np.where(alike, 0., common)
    else:
        even = np.zeros_like(ep) if mode == 'rail_odd' else .25*(ep+en)
        if mode == 'rail_even':
            return even, np.zeros_like(ep)
        odd = .5*(ep-en)
    # Normalize before squaring. Zero path cost has zero leverage.
    peak = np.maximum(cost, np.maximum(top_cost, bottom_cost))
    def relative(x):
        return np.divide(x, peak, out=np.zeros_like(peak), where=peak > 0.)
    a, t, b = relative(cost), relative(top_cost), relative(bottom_cost)
    den = a*a+.25*(t*t+b*b)
    w = np.divide(a*a, den, out=np.zeros_like(den), where=den > 0.)
    bound = np.minimum(radius, .5*abs(u))
    return even, np.clip(w*odd, -bound, bound)


def resolve(model, rails, voltage, current, vf, last, flip, branch, dual, rho, u, radius, *,
            rail_offset=None):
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
    if mode in ('forward', 'reciprocal', *MODES, *JOINT, *SHUNT, *LAG):
        table, passive = slopes(model)
        forward = eta*eta > np.maximum(rho, eps)
        if forward.any():
            alt = _device(table, passive, voltage[forward], vf[forward], last[forward], False)
            i[forward] = sum(w*(alt[:, j]-alt[:, k]) for j, k, w in weights)
            ri[forward] = .5*scale[forward]*rho[forward]
        inverse = rho*rho > np.maximum(eta, eps)
        if mode in ('reciprocal', *MODES, *JOINT, *SHUNT, *LAG) and inverse.any():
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
        if mode in PAIRED:
            mixed = (eta*rho > eps) & ~forward & ~inverse
            if mixed.any():
                v, balanced = _paired_measurements(
                    mode, table, passive, voltage[mixed], branch[mixed],
                    vf[mixed], last[mixed], rho[mixed], eta[mixed])
                voltage = voltage.copy()
                voltage[mixed] = v
                j, k = model['balance']['pair']
                p, q = flip[k], flip[j]
                up, un = v[:, j]-v[:, k], v[:, p]-v[:, q]
                a, b = abs(v[:, j])+abs(v[:, k]), abs(v[:, p])+abs(v[:, q])
                updated = np.where(a < b, up, np.where(a > b, un, .5*(up+un)))
                radius[mixed] += abs(updated-u[mixed])
                u[mixed] = updated
                if mode in ('pair_kcl', 'pair_clip'):
                    port = sum(w*(balanced[:, j]-balanced[:, k]) for j, k, w in weights)
                    updated = .5*(current[mixed]+port)
                    if mode == 'pair_clip':
                        lo = np.minimum(current[mixed], dual[mixed])
                        hi = np.maximum(current[mixed], dual[mixed])
                        updated = np.clip(updated, lo, hi)
                    ri[mixed] += abs(updated-i[mixed])
                    i[mixed] = updated
        if mode in DUAL or mode in ORBIT or mode in BAND:
            mixed = (eta*rho > eps) & ~forward & ~inverse
            if mode in SUPPORTED and mixed.any():
                mixed[mixed] = _orbit_support(
                    mode, flip, last[mixed], voltage[mixed], branch[mixed],
                    table[:, 0], vf[mixed], radius[mixed], eta[mixed])
            if mixed.any():
                raw = voltage[mixed]
                v, balanced = _paired_measurements(
                    'pair_kcl' if mode == 'dual_joint' else 'pair_power',
                    table, passive, raw, branch[mixed], vf[mixed], last[mixed],
                    rho[mixed], eta[mixed])
                j, k = model['balance']['pair']
                p, q = flip[k], flip[j]
                # Subtract on the same path before comparing its reflection.
                first = (v[:, j]-v[:, k])-(raw[:, j]-raw[:, k])
                second = (v[:, p]-v[:, q])-(raw[:, p]-raw[:, q])
                half = .5*abs(current[mixed]-dual[mixed])
                policy = mode
                if mode in ORBIT or mode in BAND:
                    policy = 'dual_state' if mode == 'orbit_ratio' else 'dual_gate'
                du, di = _common_displacement(
                    policy, first, second, radius[mixed], u[mixed], i[mixed], half)
                if mode == 'dual_joint':
                    port = sum(w*(balanced[:, j]-balanced[:, k]) for j, k, w in weights)
                    change = .5*(port-dual[mixed])
                    di = np.where(du != 0., np.clip(change, -half, half), 0.)
                if mode in BAND:
                    du, radius[mixed] = _voltage_band(mode, du, radius[mixed])
                else:
                    radius[mixed] += abs(du)
                u[mixed] += du
                i[mixed] += di
                ri[mixed] += abs(di)
        if mode in RAIL:
            mixed = (eta*rho > eps) & ~forward & ~inverse
            if mixed.any():
                raw = voltage[mixed]
                j, k = model['balance']['pair']
                cost = np.minimum(abs(raw[:, j])+abs(raw[:, k]),
                                  abs(raw[:, flip[k]])+abs(raw[:, flip[j]]))
                p, n = rails[mixed].T
                top, bottom = np.zeros_like(p), np.zeros_like(n)
                ct, cb = abs(p), abs(n)
                for ch in model['network']['path']:
                    top += raw[:, ch]
                    bottom += raw[:, flip[ch]]
                    ct += abs(raw[:, ch])
                    cb += abs(raw[:, flip[ch]])
                port = u[mixed]
                even, odd = _rail_update(mode, p-(top+port), n-(bottom-port),
                                         cost, ct, cb, port, radius[mixed])
                if rail_offset is not None:
                    rail_offset[mixed] = even
                if mode != 'rail_even':
                    u[mixed] += odd
                    radius[mixed] = np.maximum(0., radius[mixed]-abs(odd))
        if mode in JOINT:
            # Both measurement groups contribute only when neither dominates.
            mixed = (eta*rho > eps) & ~forward & ~inverse
            if mode != 'transport' and mixed.any():
                alt = _device(table, passive, voltage[mixed], vf[mixed], last[mixed], False)
                third = sum(w*(alt[:, j]-alt[:, k]) for j, k, w in weights)
                if mode in ROBUST:
                    half = .5*abs(current[mixed]-dual[mixed])
                    i[mixed] += _limited(mode, third-i[mixed], half)
                elif mode == 'consensus':
                    lo = np.minimum(current[mixed], dual[mixed])
                    hi = np.maximum(current[mixed], dual[mixed])
                    i[mixed] = np.clip(third, lo, hi)
                else:
                    i[mixed] = (2*i[mixed]+third)/3.
            if mode in SIGNED:
                j, k = model['balance']['pair']
                p, q = flip[k], flip[j]
                center = .5*((voltage[:, j]-voltage[:, k])+(voltage[:, p]-voltage[:, q]))
                # Both displacements reverse with the physical port.
                ri = (ri, .5*(current-dual), u-center, mixed)
    return i, u, radius, branch, voltage, ri


def uncertainty(ri, radius, law, mode=None):
    """Propagate two measured lag scales into the one-step innovation."""
    def previous(x):
        return np.r_[x[0], x[:-1]]
    if isinstance(ri, tuple):
        bound, di, du, active = ri
        b, a, c, d, e = law
        history = (a*di+c*du)+(d*previous(di)+e*previous(du))
        err = abs((di-b*du)-previous(history))
        envelope = uncertainty(bound, radius, law)
        use = active & previous(active) & previous(previous(active))
        use[:2] = False
        return np.where(use, np.minimum(err, envelope), envelope)
    b, a, c, d, e = abs(law)
    if mode == 'instant':
        return ri+b*radius
    if mode == 'rms':
        rh = ((a*ri)**2+(c*radius)**2)+((d*previous(ri))**2+(e*previous(radius))**2)
        return np.sqrt((ri**2+(b*radius)**2)+previous(rh))
    rh = (a*ri+c*radius)+(d*previous(ri)+e*previous(radius))
    return ri+b*radius+previous(rh)
