"""Experimental split-bus port law. Only completed electrical histories enter inference.

Fit the voltage subspace, its current dual, and a discrete load admittance.
At prediction time eliminate internal potentials for each feasible switch state.
All modes share the same network and mirrored orientation.
"""
from itertools import combinations, product

import math
import numpy as np

from .mirror import augment, reversal


def step(times):
    if times is None or len(times) < 2:
        raise ValueError("Provide consecutive solver timestamps in seconds")
    delta = np.diff(times)
    dt = float(np.median(delta))
    if dt <= 0 or not np.allclose(delta, dt, rtol=1e-7, atol=0):
        raise ValueError("Expected an uninterrupted uniform simulation step")
    return float(f"{dt:.10g}")


def _fields(x, names, n):
    cols = dict(zip(names, x.T))
    def take(prefix, suffix):
        return np.stack([cols[f'{prefix}{j+1}{suffix}'] for j in range(n)], axis=1)
    def gates(suffix):
        return np.stack([cols.get(f'G{j+1}{suffix}', np.zeros(len(x))) for j in range(n)], axis=1)
    return (np.stack([cols['Udcp1_prev'], cols['Udcn1_prev']], axis=1),
            take('vce', '_prev'), cols['io_prev'], cols['vfvd'], gates(''), gates('_prev'))


def _network(rails, v, i, current):
    n = v.shape[1]
    B = np.linalg.lstsq(rails, v, rcond=None)[0]
    _, s, vh = np.linalg.svd(v - rails @ B, full_matrices=False)
    N = vh[s > s[0] * 1e-8].T
    H = B @ (np.eye(n) - N @ N.T)
    w = -np.linalg.lstsq(current[:, None], i @ N, rcond=None)[0].ravel()
    if (not N.size or np.linalg.norm(w) < 1e-6 or
            np.max(abs(i @ N + current[:, None] * w)) > 1e-8 * np.max(abs(i))):
        raise ValueError("No consistent current dual")
    for size in range(1, n+1):
        paths = [list(ids) for ids in combinations(range(n), size)
                 if np.max(abs(N[list(ids)].sum(axis=0) + w)) < 1e-8]
        if paths:
            break
    if len(paths) != 1:
        raise ValueError("Need a unique shortest positive rail path")
    path = paths[0]
    alpha = np.array([1., 0.]) - H[:, path].sum(axis=1)
    return dict(N=N.tolist(), H=H.tolist(), w=w.tolist(), path=path, alpha=alpha.tolist())


def _port(rails, v, path, order):
    positive = rails[:, 0] - v[:, path].sum(axis=1)
    negative = rails[:, 1] - v[:, order[path]].sum(axis=1)
    return 0.5 * (positive - negative)


def _conductance(v, i, drop, state, passive):
    """Pool by component type. Account for the off slope on both polarities."""
    G = np.zeros((v.shape[1], 3))
    for diode in np.unique(passive):
        cols = passive == diode
        vf = drop[:, None]
        offset = vf if diode else 0.
        off = state[:, cols] == 0
        volts = v[:, cols] + offset
        def slope(x, y, rows):
            if not np.any(rows) or not np.any(x[rows]):
                raise ValueError("Component law lacks observations")
            return float(np.linalg.lstsq(x[rows][:, None], y[rows], rcond=None)[0][0])
        g = slope(volts, i[:, cols], off)
        G[cols, 0] = g
        for s, sign in [(1, 1), (2, -1)]:
            if diode and s == 2:
                continue
            excess = v[:, cols] + sign * vf
            G[cols, s] = g + slope(excess, i[:, cols] - g * volts, state[:, cols] == s)
    if np.any(G[:, 0] <= 0) or np.any(G[:, 1] <= G[:, 0]) or np.any(G[~passive, 2] <= G[~passive, 0]):
        raise ValueError("Expected positive off slopes and stronger conducting slopes")
    return G


class _Unidentified(ValueError):
    """A candidate lag order lacks independent excitation."""


def _regression(x, order):
    rows = np.vstack(x)
    # Columns I, U, I1, U1, I2, U2. Reweight outliers within calibration only.
    mat = rows[:, 1:2+2*order]
    keep = np.ones(len(mat), bool)
    for _ in range(3):
        coef, _, rank, _ = np.linalg.lstsq(mat[keep], rows[keep, 0], rcond=1e-11)
        if rank != mat.shape[1] or coef[0] <= 0:
            raise _Unidentified("Cannot identify the port recurrence")
        err = abs(mat @ coef - rows[:, 0])
        keep = err <= np.quantile(err, .995)
    return np.pad(coef, (0, 5-len(coef)))


def _reverse(v, vf, gate, last):
    margin = -np.min((v + vf[:, None])*last, axis=1)
    held = (last == gate).all(axis=1)
    edge = np.r_[False, (last[1:] != last[:-1]).any(axis=1)]
    return margin, held & (margin > 0), edge


def _compensate(samples, law):
    """A signed memory correction when a driven path is conducting in reverse."""
    table = np.vstack(samples)
    margin, edge, I = table[:, :3].T
    residual = table[:, 3] - table[:, 4:] @ law
    steady = (edge == 0) & (I != 0)
    switched = (edge == 1) & (I != 0)
    if min(steady.sum(), switched.sum()) < 32:
        return None
    def estimate(k):
        return float(np.median(residual[k] / I[k]))
    options = []
    for cut in np.unique(np.quantile(margin[switched], np.arange(8, 93)/100)):
        left, right = switched & (margin <= cut), switched & (margin > cut)
        if min(left.sum(), right.sum()) < 8:
            continue
        low, high = estimate(left), estimate(right)
        err = np.sum((residual[left]-low*I[left])**2) + np.sum((residual[right]-high*I[right])**2)
        options.append((err, float(cut), low, high))
    if not options:
        return None
    _, cut, low, high = min(options)
    return dict(held=estimate(steady), cut=cut, low=low, high=high)


_SCALES = ('voltage', 'current', 'memory')


def _reference(basis, current, memory):
    """An even scale under simultaneous reversal of port current and history."""
    if basis == 'voltage':
        return np.ones_like(current)
    if basis == 'current':
        return np.abs(current)
    if basis == 'memory':
        return np.abs(current - memory)
    raise ValueError("Unknown reverse-margin scale")


def _partition(samples, law, basis):
    """Fit two slopes through zero. Compare every distinct interval in O(n log n)."""
    table = np.vstack(samples)
    margin, edge, current = table[:, :3].T
    b, a, c, d, e = law
    target, voltage, _, u1, i2, u2 = table[:, 3:].T
    memory = a*current + c*u1 + d*i2 + e*u2
    residual = target - b*voltage - memory
    steady = (edge == 0) & (current != 0)
    switched = (edge == 1) & (current != 0)
    if min(steady.sum(), switched.sum()) < 32:
        return None
    scale = _reference(basis, current, memory)
    # Positive margin and zero scale always enter the upper branch at inference.
    ratio = np.divide(margin, scale, out=np.full_like(margin, np.inf), where=scale > 0)
    ids = np.flatnonzero(switched)
    ids = ids[np.argsort(ratio[ids], kind='stable')]
    z = ratio[ids]
    split = np.flatnonzero((z[:-1] < z[1:]) & np.isfinite(z[1:])) + 1
    split = split[(split >= 8) & (split <= len(ids)-8)]
    if not len(split):
        return None
    i, r = current[ids], residual[ids]

    def sums(v):
        return np.cumsum(v)[split-1], np.cumsum(v[::-1])[len(v)-split-1]

    ll, rr = sums(i*i)
    lr, sr = sums(i*r)
    if not np.all((ll > 0) & (rr > 0)):
        return None
    left, right = lr/ll, sr/rr
    # Minimizing squared residual is equivalent to maximizing explained energy.
    best = np.argmax(lr*left + sr*right)
    pos = split[best]
    lo, hi = z[pos-1], z[pos]
    cut = lo + (hi-lo)*.5
    if not lo <= cut < hi or not np.array_equal(
            margin[ids] <= cut*scale[ids], np.arange(len(ids)) < pos):
        return None
    return dict(basis=basis, cut=float(cut), low=float(left[best]), high=float(right[best]),
                held=float(np.median(residual[steady] / current[steady])))


def _switch_loss(samples, law, correction):
    """Secondary training loss on held reverse paths just after a gate change."""
    table = np.vstack(samples)
    margin, edge, current = table[:, :3].T
    b, a, c, d, e = law
    target, voltage, _, u1, i2, u2 = table[:, 3:].T
    h = a*current + c*u1 + d*i2 + e*u2
    scale = _reference(correction.get('basis', 'voltage'), current, h)
    low = margin <= correction['cut'] * scale
    adjusted = h + current * np.where(low, correction['low'], correction['high'])
    return float(np.sum((target - b*voltage - adjusted)[edge == 1]**2))


def fit(data, symmetries, order=2, compensate=False, *, basis=None):
    """Fit only on complete training groups. Always include signed mirror trajectories."""
    return _fit(data, symmetries, order, compensate, basis, False)[0]


def _fit(data, symmetries, order, compensate, basis, measure):
    if order not in (1, 2):
        raise ValueError("Invalid recurrence order")
    if basis is not None and (basis not in _SCALES or not compensate):
        raise ValueError("A margin scale requires reverse compensation")
    n = len(data.channels)
    if n > 8 or data.time is None:
        raise ValueError("Expected a small split-bus cell with recorded step")
    _, _, flip = reversal(data.names, data.channels, symmetries)
    a = augment(data, symmetries)
    rails, v, I, vf, gate, last = _fields(a.X, a.names, n)
    cols = dict(zip(a.names, a.X.T))
    i = np.stack([cols[f'ice{j+1}_prev'] for j in range(n)], axis=1)
    s = np.stack([cols[f's{j+1}_prev'] for j in range(n)], axis=1)
    passive = np.array([f'G{j+1}' not in cols for j in range(n)])
    net = _network(rails, v, i, I)
    G = _conductance(v, i, vf, s, passive)
    u = _port(rails, v, net['path'], flip)
    if not np.allclose(u, rails[:, 0] - v[:, net['path']].sum(axis=1), rtol=1e-8, atol=1e-11):
        raise ValueError("Invalid signed rail symmetry")
    base, periods, residuals = [], set(), []
    for group in np.unique(a.group):
        k = np.flatnonzero(a.group == group)
        periods.add(step(a.time[k]))
        if (len(k) < 16 or not np.array_equal(last[k[1:]], gate[k[:-1]]) or
                not np.array_equal(s[k[1:]], a.y[k[:-1]])):
            raise ValueError("Need contiguous aligned gate and state histories")
        # Identify the span of one parallel load excursion on the training group.
        strong = abs(I[k]) > .25 * np.quantile(abs(I[k]), .9)
        high = np.flatnonzero(strong & (I[k]*u[k] > G.max()*u[k]**2))
        t = np.arange(2, len(k))
        rows = np.column_stack([v0[k[t-lag]] for lag in range(3) for v0 in (I, u)])
        if len(high) >= 8 and high[0] > 16:
            rows = rows[t < high[0]]
        base.append(rows)
        if compensate:
            margin, eligible, edge = _reverse(v[k], vf[k], gate[k], last[k])
            ix = np.arange(1, len(rows)+1)
            residuals.append(np.column_stack((margin[ix], edge[ix], I[k[ix]], rows))[eligible[ix]])
    if len(periods) != 1:
        raise ValueError("Calibrate at one step, then supply the actual replay step")
    law = _regression(base, order)
    correction = None
    if compensate:
        correction = (_compensate(residuals, law) if basis is None else
                      _partition(residuals, law, basis))
    loss = _switch_loss(residuals, law, correction) if correction and measure else 0.
    schema = 'port-law-v3' if correction and basis is not None else 'port-law-v2'
    model = dict(schema=schema, names=a.names, channels=a.channels, symmetries=symmetries,
                 step=periods.pop(), network=net, slopes=G.tolist(), passive=passive.tolist(),
                 law=law.tolist(), scale=float(G.max()), signal=float(abs(I).max()),
                 correction=correction, paired_rows=len(a.X))
    return model, loss


def _resize(law, ratio):
    """Scale the dynamic impulse response and map discrete poles to the new step."""
    if ratio == 1.:
        return law
    b, a, c, d, e = law
    # Keep the DC gain of the dynamic branch.
    if d == 0 and e == 0:
        if a <= 0:
            raise ValueError("Cannot resample a nonpositive first-order pole")
        A, D, E = a**ratio, 0., 0.
    else:
        poles = np.roots([1., -a, -d]).astype(complex)**ratio
        if abs(sum(poles).imag) > 1e-8 or abs(poles.prod().imag) > 1e-8:
            raise ValueError("No real pole mapping")
        A, D, E = sum(poles).real, -poles.prod().real, ratio*e
    B = ratio*b
    C = (b+c+e)*(1-A-D)/(1-a-d)-B-E
    return np.array([B, A, C, D, E])


def _memory(I, u, law, scale, signal, last, radius=None, smooth=False, observer=None):
    """Observe a changing parallel conductance using only completed (I,U) samples.

    Under constant G the residual has the factor U-a*U1-d*U2. Avoid division
    when the dynamic port provides little excitation. Do not update any
    network, recurrence or threshold parameter during inference.
    """
    b, a, c, d, e = law.tolist()
    h = np.empty_like(I)
    admittance = np.zeros_like(I)
    g = 0.
    from .port_resolution import BAND, DUAL, LAG, ORBIT, PAIRED, SHUNT, TRUST
    trust = (observer in TRUST or observer in PAIRED or observer in DUAL
             or observer in ORBIT or observer in BAND or observer == 'budget_clip')
    pair = observer == 'budget_pair'
    limit_gain = observer in ('budget_span', 'budget_clip')
    controlled = observer in SHUNT
    lag = observer in LAG
    joint = observer == 'lag_joint'
    debit = joint or observer == 'lag_budget'
    # A common error in the two lags contributes (a+d) times its size.
    shared = (joint or observer in ('lag_equal', 'trust_joint')) and a*(a+d) > 0. and abs(a+d) >= .5*abs(a)
    center = (observer == 'lag_center' or (trust and observer != 'trust_joint')) and d < 0.
    peak = observer in ('envelope', 'variance')
    project = observer in ('project', 'envelope')
    maximum = 0.
    older = float(I[0])
    up = float(u[0])
    upp = up
    threshold = signal * .001
    unchanged = np.r_[False, np.all(last[1:] == last[:-1], axis=1)]
    for k, (it, ut) in enumerate(zip(I.tolist(), u.tolist())):
        if k:
            drift = it - h[k-1] - b*ut
            error = drift - g*ut
            bound = 0. if radius is None else float(radius[k])
            # A load change can be observable even with no change in gates.
            if g and abs(error) > threshold + (b+g)*bound and abs(drift) < .5*abs(error):
                g = 0.
                older = it
                up = ut
            elif not g and abs(error) > threshold and ut:
                candidate = drift / ut
                if candidate > scale and ((unchanged[k] and abs(ut) < abs(up)) or it/ut > scale):
                    g = candidate
                    maximum = 0.
                    older = it - g*ut
                    up = ut
            elif g:
                if radius is not None:
                    ut += max(-bound, min(bound, error/(g+b)))
                    error = it - h[k-1] - (g+b)*ut
                    if controlled:
                        # Current uncertainty from this voltage interval. The
                        # peak is causal and resets when a new shunt appears.
                        q = (g+b)*bound
                        if peak:
                            maximum = max(maximum, q)
                            q = maximum
                        if q > threshold:
                            if project:
                                error = 0.
                            else:
                                ratio = threshold/q
                                error *= ratio*ratio if peak else ratio
                            ut = (it-h[k-1]-error)/(g+b)
                    # A more precise observation can constrain the older
                    # dynamic current before we advance the recurrence.
                    if smooth and a and radius[k-1] > bound:
                        limit = g*radius[k-1]
                        wide = lag and limit > threshold
                        coefficient = a+d if wide and shared else a
                        move = (a*error/(1.-d) if wide and center
                                else error/coefficient)
                        if wide and pair:
                            # Minimum norm correction to a*j1 + d*j2, clipped
                            # independently by each completed measurement.
                            norm = a*a+d*d
                            move = a*error/norm
                            bound2 = g*radius[k-2]
                            lag2 = max(-bound2, min(bound2, d*error/norm))
                        taper = 1.-bound/radius[k-1]
                        shift = max(-limit, min(limit, move))
                        if wide and trust:
                            # Current uncertainty removed above the load tolerance.
                            removed = (limit-threshold)*taper
                            if observer == 'trust_linear':
                                weight = removed/limit
                            elif observer == 'trust_ratio':
                                ratio = removed/(removed+threshold)
                                weight = ratio*ratio/(ratio*ratio+(1.-ratio)*(1.-ratio))
                            else:
                                ratio = 1. if removed >= threshold else removed/threshold
                                weight = ratio*ratio
                            base = max(-limit, min(limit, error/a))
                            shift = base+weight*(shift-base)
                        shift *= taper
                        if wide and observer == 'budget_lag':
                            error -= a*weight*shift
                        if wide and pair:
                            # The second lag expires after this observation.
                            error -= a*shift+d*(weight*taper*lag2)
                        if wide and observer == 'trust_joint':
                            error -= coefficient*weight*shift
                        older += shift
                        if wide and debit:
                            # Only unexplained innovation can identify a change in G.
                            error -= coefficient*shift
                if ut and abs(it) > threshold:
                    du = ut-a*up-d*upp
                    cut = .5*max(abs(ut), abs(up), abs(upp))
                    if joint and radius is not None:
                        # Propagate the voltage intervals through the same two lags.
                        span = bound+abs(a)*radius[k-1]+abs(d)*radius[k-2]
                        if g*span > threshold:
                            cut = max(cut, span)
                    if limit_gain and smooth and radius is not None:
                        # Only prior voltages contribute here. The current
                        # interval has already been charged by clipping ut.
                        width = g*(abs(a)*radius[k-1]+abs(d)*radius[k-2])
                        if width > threshold:
                            if observer == 'budget_span':
                                error *= threshold/width
                            else:
                                error = math.copysign(max(0., abs(error)-width), error)
                    if abs(du) > cut:
                        change = error / du
                        if abs(change) < .5*g:
                            older -= change*up
                            g += change
        current = it-g*ut
        h[k] = a*current+c*ut+d*older+e*up
        admittance[k] = g
        older, upp, up = current, up, ut
    return h, admittance


def _maps(model, gate, Y):
    """Eliminate internal node potentials. V = M @ [P, N, memory, Vf]."""
    net = model['network']
    N, H, w, alpha = (np.array(net[k]) for k in ('N', 'H', 'w', 'alpha'))
    G, passive = np.array(model['slopes']), np.array(model['passive'])
    states = np.array(list(product(*(range(3 if g else 2) for g in gate))), dtype=np.int8)
    gs = G[np.arange(len(G)), states]
    beta = (gs-G[:, 0])*np.where(states == 1, 1, np.where(states == 2, -1, 0))
    beta[:, passive] = gs[:, passive]
    left = N.T[None] * gs[:, None]
    A = left @ N + Y * np.outer(w, w)
    R = np.empty((len(states), len(w), 4))
    R[:, :, :2] = left @ H.T + Y * np.outer(w, alpha)
    R[:, :, 2], R[:, :, 3] = w, beta @ N
    Q = np.linalg.solve(A, -R)
    U = w @ Q
    U[:, :2] += alpha
    V = N @ Q
    V[:, :, :2] += H.T
    return states, V, U


def _fallback(states, V, U, gate, rows, previous, steady, shunt):
    n = len(gate)
    result = np.empty((len(rows), n), dtype=np.int8)
    # Fixed summation order keeps classification independent of batch size.
    for start in range(0, len(rows), 256):
        sl = slice(start, start+256)
        x = rows[sl]
        v = np.einsum('ij,stj->ist', x, V)
        g = shunt[sl, None]
        u = np.einsum('ij,sj->is', x, U)
        v += (g*u/(1.-g*U[:, 2]))[:, :, None]*V[:, :, 2]
        vf = x[:, None, 3:4]
        violation = np.where(states == 1, v+vf, np.where(states == 2, vf-v,
                             np.maximum(-v-vf, np.where(gate, v-vf, -np.inf))))
        worst = violation.max(axis=2)
        pick = worst.argmin(axis=1)
        best = worst[np.arange(len(pick)), pick]
        if np.any(best > 1e-8 * np.maximum(abs(x).max(axis=1), 1e-15)):
            raise ValueError("No consistent affine state")
        chosen = states[pick]
        tol = 128*np.finfo(float).eps * abs(x[:, :2]).max(axis=1, keepdims=True)
        tiny = (abs(v[np.arange(len(pick)), pick]) < tol) & (vf[:, 0] == 0) & steady[sl, None]
        old = previous[sl]
        prior = np.where(old < 0, 1, np.where(gate & (old > 0), 2, 0))
        result[sl] = np.where(tiny, prior, chosen)
    return result


def _solve(model, gate, Y, rows, previous, steady, shunt):
    states, V, U = _maps(model, gate, Y)
    weights = np.cumprod(np.r_[1, np.where(gate, 3, 2)[::-1][:-1]])[::-1]
    vf = rows[:, 3:4]
    def classify(v, f):
        return np.where(v < -f, 1, np.where(gate & (v > f), 2, 0)).astype(np.int8)
    predicted = classify(previous, vf)
    active = np.arange(len(rows))
    tol = np.finfo(float).eps * 128 * abs(rows[:, :2]).max(axis=1)
    for _ in range(6):
        ids = predicted[active] @ weights
        v = np.einsum('ij,ikj->ik', rows[active], V[ids])
        # One rank-one update for the observed parallel branch.
        g = shunt[active]
        u = np.einsum('ij,ij->i', rows[active], U[ids])
        v += (g*u/(1.-g*U[ids, 2]))[:, None]*V[ids, :, 2]
        next_state = classify(v, vf[active])
        settled = (predicted[active] == next_state).all(axis=1)
        near_zero = (abs(v) <= tol[active, None]).any(axis=1) & (vf[active, 0] == 0)
        predicted[active] = next_state
        active = active[~settled | near_zero]
        if not len(active):
            break
    if len(active):
        predicted[active] = _fallback(states, V, U, gate, rows[active], previous[active], steady[active], shunt[active])
    return predicted


def _basis(model):
    if 'resolution' in model and 'edge' not in model:
        raise ValueError("Measurement observer requires an edge residual")
    if 'edge' in model and 'boundary' not in model:
        raise ValueError("Edge residual requires a boundary model")
    basis = (model['correction'] or {}).get('basis')
    if 'boundary' in model:
        from .port_boundary import checked
        checked(model)
        if basis is None or basis in _SCALES:
            return basis
        raise ValueError("Invalid boundary margin scale")
    if 'balance' in model:
        if model['schema'] == 'port-law-v4' and (basis in _SCALES or basis is None):
            return basis
        raise ValueError("Invalid observer schema")
    if model['schema'] == 'port-law-v2' and basis is None:
        return None
    if model['schema'] == 'port-law-v3' and basis in _SCALES:
        return basis
    raise ValueError("Unknown or inconsistent port law and margin scale")


def predict(model, x, dt, diagnostics=False):
    """Predict one continuous trajectory. Reset history on each call. No labels or state feedback."""
    basis = _basis(model)
    if not 0 < dt < np.inf:
        raise ValueError("Expected positive step in seconds")
    names, channels = model['names'], model['channels']
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or x.shape[1] != len(names) or not np.isfinite(x).all():
        raise ValueError("Invalid input matrix")
    _, _, flip = reversal(names, channels, model['symmetries'])
    rails, v, I, vf, gates, last = _fields(x, names, len(channels))
    if not np.isin(gates, (0, 1)).all() or not np.isin(last, (0, 1)).all() or (vf < 0).any():
        raise ValueError("Invalid gates or forward drops")
    if not np.array_equal(last[1:], gates[:-1]):
        raise ValueError("Reset at trajectory boundaries and provide contiguous gate history")
    radius = branch = ri = rail_offset = None
    if 'balance' in model:
        from .port_balance import observe, prior_signs
        if 'resolution' in model:
            from .port_resolution import RAIL
            if model['resolution'] in RAIL and model['resolution'] != 'rail_odd':
                rail_offset = np.zeros_like(I)
            I, u, radius, branch, v, ri = observe(
                model, x, rails, v, I, flip, resolve_inputs=(vf, last),
                rail_offset=rail_offset)
        else:
            I, u, radius, branch = observe(model, x, rails, v, I, flip)
    else:
        u = _port(rails, v, model['network']['path'], flip)
    ratio = dt/model['step']
    law = _resize(np.array(model['law']), ratio)
    boundary = model.get('boundary', {})
    mode = boundary.get('mode')
    h, g = _memory(I, u, law, model['scale'], model['signal'], last, radius,
                   smooth=mode in ('history', 'joint'), observer=model.get('resolution'))
    if 'edge' in model:
        from .port_edge import adjustment
        from .port_resolution import uncertainty
        err = None if ri is None else uncertainty(ri, radius, law, model.get('resolution'))
        delta = adjustment(model, I, u, law[0], h, g, radius, v, vf, gates, last, error=err)
    steady = (gates == last).all(axis=1)
    if mode in ('rails', 'joint'):
        path = model['network']['path']
        top = v[:, path].sum(axis=1)
        bottom = v[:, flip[path]].sum(axis=1)
        if rail_offset is not None:
            top += rail_offset
            bottom += rail_offset
        rails = np.column_stack((top + u, bottom - u))
    corr = model['correction']
    if corr:
        margin, eligible, edge = _reverse(v, vf, gates, last)
        cut = corr['cut'] if basis is None else corr['cut'] * _reference(basis, I, h)
        slope = np.where(edge, np.where(margin <= cut, corr['low'], corr['high']), corr['held'])
        h += np.where(eligible & (g == 0), slope*I*ratio**2, 0.)
    if mode in ('bias', 'joint'):
        held, switched = boundary['gains']
        gain = np.where(steady, held, switched)
        h += np.where((I*u > 0.) & (g == 0.), gain*I*ratio**2, 0.)
    if 'edge' in model:
        h += delta
    y = np.full_like(I, law[0])
    if branch is not None:
        v = prior_signs(v, branch, flip, gates, last, vf, I, allow_current='resolution' in model)
    # Select the same orientation of each orbit, then undo that permutation.
    fields = np.column_stack((I, rails[:, 0]-rails[:, 1], v-v[:, flip], gates-gates[:, flip],
                              last-last[:, flip], h))
    change = fields[np.arange(len(fields)), (fields != 0).argmax(axis=1)] < 0
    rails[change] = rails[change, ::-1]
    v[change] = v[change][:, flip]
    gates[change] = gates[change][:, flip]
    h[change] *= -1
    rows = np.column_stack((rails, h, vf))
    result = np.empty_like(gates, dtype=np.int8)
    keys, code = np.unique(np.column_stack((gates, y)), axis=0, return_inverse=True)
    for j, key in enumerate(keys):
        k = np.flatnonzero(code.ravel() == j)
        result[k] = _solve(model, key[:-1].astype(bool), key[-1], rows[k], v[k], steady[k], g[k])
    result[change] = result[change][:, flip]
    fixed = ~(fields != 0).any(axis=1)
    if not np.array_equal(result[fixed], result[fixed][:, flip]):
        raise ValueError("Asymmetric solution at an invariant input")
    if diagnostics:
        return result, dict(mode=(g>0).astype(int), shunt=g, laws=law, memory=np.where(change, -h, h))
    return result


def search(data, symmetries, *, relative=False, balance=None, boundary=None):
    """Rank by training X, S, order, correction use, then optional electrical loss."""
    if boundary is not None:
        if balance not in (None, 'signed'):
            raise ValueError("Boundary calibration requires the signed observer")
        from .port_boundary import calibrate
        base = search(data, symmetries, relative=True, balance='signed')
        return calibrate(base, data, boundary)
    if balance is not None:
        from .port_balance import attach
        return attach(search(data, symmetries, relative=relative), balance)
    trials = []
    modes = (None, 'legacy') + (_SCALES if relative else ())
    for order, mode in product((1, 2), modes):
        compensate = mode is not None
        basis = mode if mode in _SCALES else None
        try:
            model, loss = _fit(data, symmetries, order, compensate, basis, relative)
        except _Unidentified:
            continue
        score = np.zeros(2, dtype=int)
        for g in np.unique(data.group):
            k = data.group == g
            y = predict(model, data.X[k], model['step'])
            score += [np.sum((y == 0) != (data.y[k] == 0)), np.sum(y != data.y[k])]
        trials.append(((*score.tolist(), order, compensate, loss, modes.index(mode)), model))
    if not trials:
        raise ValueError("No identifiable port recurrence")
    key, model = min(trials, key=lambda t: t[0])
    model['selection'] = dict(order=key[2], compensate=key[3])
    model['training'] = [dict(order=k[2], compensate=k[3], x=k[0], s=k[1]) for k, _ in trials]
    if relative:
        model['selection']['mode'] = modes[key[5]]
        for entry, (k, candidate) in zip(model['training'], trials):
            entry['mode'] = modes[k[5]]
            entry['edge_sse'] = k[4] if candidate['correction'] else None
    return model


def main():
    import argparse
    import json
    from pathlib import Path
    from .physics import Trace

    parser = argparse.ArgumentParser(description="Experimental signed split-bus port search")
    commands = parser.add_subparsers(dest='action', required=True)
    train = commands.add_parser('fit')
    train.add_argument('train', type=Path)
    train.add_argument('symmetry', type=Path, help="JSON list of declared symmetries")
    train.add_argument('output', type=Path)
    train.add_argument('--relative', action='store_true', help='Search invariant reverse-margin scales')
    train.add_argument('--balance', action='store_true', help='Reconcile redundant port measurements')
    train.add_argument('--boundary', action='store_true', help='Fit mirrored switching boundaries')
    residual = train.add_mutually_exclusive_group()
    residual.add_argument('--resolution', choices=('sign', 'spread', 'forward', 'reciprocal', 'instant', 'local', 'rms', 'deferred',
                                                    'transport', 'triple', 'consensus', 'hybrid',
                                                    'bracket', 'winsor', 'biweight', 'cauchy',
                                                    'project', 'damp', 'envelope', 'variance',
                                                    'lag_equal', 'lag_center', 'lag_budget', 'lag_joint',
                                                    'trust_linear', 'trust_square', 'trust_ratio', 'trust_joint',
                                                    'pair_mean', 'pair_power', 'pair_kcl', 'pair_clip',
                                                    'dual_min', 'dual_gate', 'dual_joint', 'dual_state',
                                                    'orbit_fixed', 'orbit_flow', 'orbit_clear', 'orbit_ratio',
                                                    'band_move', 'band_inner', 'band_overlap', 'band_dual',
                                                    'budget_lag', 'budget_pair', 'budget_span', 'budget_clip',
                                                    'rail_joint', 'rail_odd', 'rail_even', 'rail_concord'),
                          help='Fit a guarded residual and attach a dual measurement observer')
    residual.add_argument('--edge', choices=('edge', 'guard', 'soft', 'bounded'),
                       help='Experimental paired residual after a gate transition')
    replay = commands.add_parser('predict')
    replay.add_argument('model', type=Path)
    replay.add_argument('inputs', type=Path, help="NPZ with X and names for a single trajectory")
    replay.add_argument('seconds', type=float)
    replay.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.action == 'fit':
        data = Trace.read(args.train)
        model = search(data, json.loads(args.symmetry.read_bytes()),
                       relative=args.relative or args.balance, balance='signed' if args.balance else None,
                       boundary='joint' if args.boundary or args.edge or args.resolution else None)
        if args.edge or args.resolution:
            from .port_edge import calibrate
            model = calibrate(model, data, args.edge or 'guard')
            if args.resolution:
                from .port_resolution import attach
                model = attach(model, args.resolution)
        with args.output.open('x', encoding='utf8') as f:
            json.dump(model, f, indent=2, allow_nan=False)
    else:
        model = json.loads(args.model.read_bytes())
        with np.load(args.inputs, allow_pickle=False) as inputs:
            if inputs['names'].tolist() != model['names']:
                raise ValueError("Expected training column order")
            if 'group' in inputs and np.unique(inputs['group']).size != 1:
                raise ValueError("Reset at each trajectory boundary")
            if 'time' in inputs and not np.isclose(step(inputs['time']), args.seconds, rtol=1e-7, atol=0):
                raise ValueError("Step disagrees with timestamps")
            y = predict(model, inputs['X'], args.seconds)
        with args.output.open('xb') as f:
            np.save(f, y)


if __name__ == '__main__':
    main()
