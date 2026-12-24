"""Compile calibrated port laws to a shared scalar graph and select trial depth."""
from functools import reduce

import numpy as np

from . import coupled
from .persistence import release_factor
from .physics import model_cost, predict, recursive_predictions


def _columns(n):
    for key, prefix, suffix in [('g', 'G', ''), ('gp', 'G', '_prev'),
                                ('v', 'vce', '_prev'), ('i', 'ice', '_prev'),
                                ('v2', 'vce', '_prev2'), ('i2', 'ice', '_prev2'),
                                ('previous', 's', '_prev')]:
        yield key, [f"{prefix}{j+1}{suffix}" for j in range(n)]
    yield 'dc', ['udc_prev']
    yield 'dc2', ['udc_prev2']
    yield 'vf', ['vfvd']


def compile_trials(model, inputs, channels, stages, persistence='off'):
    """Translate a two-mode network into primitive expressions. No runtime fitting."""
    factor = release_factor(persistence)
    n = model['ports']
    if len(channels) != n or type(stages) is not int or not 1 <= stages <= 6:
        raise ValueError("Expected aligned ports and one to six synchronous trials")
    bindings, memo = [], {}

    class Term(str):
        def __add__(self, other):
            return bind('add', self, other)

        __radd__ = __add__

        def __sub__(self, other):
            return bind('sub', self, other)

        def __rsub__(self, other):
            return bind('sub', other, self)

        def __mul__(self, other):
            return bind('mul', self, other)

        __rmul__ = __mul__

        def __abs__(self):
            return bind('abs', self)

    def bind(op, *children):
        expr = (op, *children)
        if expr not in memo:
            key = Term('t_port_' + str(len(bindings)))
            bindings.append((key, expr))
            memo[expr] = key
        return memo[expr]

    def choose(flag, a, b):
        return bind('where', flag, a, b)

    def lookup(state, values):
        return choose(bind('gt', state, 1.5), values[2], choose(state, values[1], values[0]))

    fields = {k: list(map(Term, names)) for k, names in _columns(n)}
    if any(name not in inputs for seq in fields.values() for name in seq):
        raise ValueError("Incomplete electrical history")
    dc, dc2, vf = (fields[k][0] for k in ('dc', 'dc2', 'vf'))
    previous, gates = fields['previous'], fields['g']
    G, B = model['G'], model['B']
    h, R, c, s, ch, sh = (model[k] for k in ('h', 'R', 'c', 's', 'ch', 'sh'))
    bias, T = model['bias'], model['T']
    changed = []
    for j, last in enumerate(previous):
        # Use the most recent path from the host and reconstruct the older
        # path from completed electrical data. Equal distances choose low IDs.
        errors = [abs(fields['v2'][j]*a + vf*b - fields['i2'][j]) for a, b in zip(G, B)]
        better = bind('gt', errors[0], errors[1])
        best = choose(better, errors[1], errors[0])
        older = choose(bind('gt', best, errors[2]), 2, better)
        changed.append(bind('pos', abs(last-older)))
    switched = reduce(lambda a, b: bind('or', a, b), changed)

    def projection(axis):
        def dot(key):
            return sum(x*T[j][axis] for j, x in enumerate(fields[key]))
        mean = sum(b*T[j][axis] for j, b in enumerate(bias))
        return 0-dot('i'), 0-dot('i2'), dot('v')-mean*dc, dot('v2')-mean*dc2

    def balance(states, trial):
        # Compute local reciprocal conductances directly, avoiding tables
        # that grow exponentially with the number of ports in a block.
        A = C = 1+h*R
        D = f = g = 0.
        factors = []
        for block in model['blocks']:
            ids, alpha = block['ids'], block['a']
            r, t = block['w']
            slopes = [lookup(states[j], G) for j in ids]
            d = bind('inv', sum(w*(a*a) for w, a in zip(slopes, alpha)))
            A += d*(h*r*r)
            C += d*(h*t*t)
            D += d*(h*r*t)
            if trial:
                bus = sum(w*(a*bias[j]) for w, a, j in zip(slopes, alpha, ids))
                drop = sum(lookup(states[j], B)*a for j, a in zip(ids, alpha))
                offset = d*bus*dc + d*drop*vf
                f -= r*offset
                g -= t*offset
                factors.append((ids, alpha, r, t, d, offset))
        return A, D, C, f, g, factors

    x, xp, u, up = projection(0)
    y, yp, v, vp = projection(1)
    A, D, C, _, _, _ = balance(previous, False)
    U, V = u-R*x, v-R*y
    bx = choose(switched, (1+A)*U+D*V, U+up-R*xp) - (x-xp)*(1/h)
    by = choose(switched, D*U+(1+C)*V, V+vp-R*yp) - (y-yp)*(1/h)
    p, q = choose(switched, A+ch, 1+c), choose(switched, C+ch, 1+c)
    r, t = choose(switched, D+sh, s), choose(switched, D-sh, -s)
    inv = bind('inv', p*q-r*t)
    ex, ey = (q*bx-r*by)*inv, (p*by-t*bx)*inv
    xh, yh = x-h*(ch*ex-sh*ey), y-h*(sh*ex+ch*ey)
    xf, yf = -h*(c*ex-s*ey), -h*(s*ex+c*ey)
    states = [choose(bind('pos', abs(g-old)), 2*g, last)
              for g, old, last in zip(gates, fields['gp'], previous)]
    lo, hi = [a*vf for a in model['bounds']]
    for stage in range(stages):
        A, D, C, f, g, factors = balance(states, True)
        inv = bind('inv', A*C-D*D)
        p, q = xh+h*f, yh+h*g
        mx, my = (C*p-D*q)*inv, (A*q-D*p)*inv
        p, q = mx+xf+h*f, my+yf+h*g
        endx, endy = (C*p-D*q)*inv, (A*q-D*p)*inv
        for ids, alpha, r, t, d, offset in factors:
            shift = offset+d*(r*endx+t*endy)
            for j, a in zip(ids, alpha):
                voltage = bias[j]*dc-a*shift
                low, high = lo, hi
                if factor < 1 and stage == stages-1:
                    # Test the final voltage only. Never feed relaxed thresholds
                    # into the intermediate conductance trials.
                    edge = bind('pos', abs(gates[j]-fields['gp'][j]))
                    stable = bind('not', bind('or', changed[j], edge))
                    diode = bind('not', bind('pos', abs(previous[j]-1)))
                    driven = bind('gt', previous[j], 1.5)
                    low = choose(bind('and', stable, diode), factor*lo, lo)
                    high = choose(bind('and', stable, driven), factor*hi, hi)
                states[j] = choose(bind('gt', low, voltage), 1,
                                   choose(bind('gt', voltage, high), 2*gates[j], 0))
    return dict(format='portswitch-sr/2', inputs=inputs, channels=channels,
                bindings=[(str(key), [str(v) if isinstance(v, Term) else v for v in expr])
                          for key, expr in bindings],
                rules=list(map(str, states)), state_codes=dict(off=0, diode=1, igbt=2),
                stages=stages)


def _fit_ports(data, fraction, rotate, mirror_phase='shared'):
    # A full time prefix per trajectory is needed for the spectrum. Keep the
    # suffix for internal checking and never train across a gap in sampling.
    fit = ~data.split(fraction, 1)
    cols = dict(_columns(len(data.channels)))
    if any(n not in data.names for seq in cols.values() for n in seq):
        raise ValueError("Incomplete common-bus port history")
    if data.time is None:
        raise ValueError("Calibration requires synchronized time")
    history = {k: data.X[:, [data.names.index(n) for n in names]]
               for k, names in cols.items()}
    prev = history.pop('previous')
    train = {k: v[fit] for k, v in history.items()}
    phase_options = {}
    if mirror_phase != 'shared':
        phase_options['independent_rotation'] = True
        if mirror_phase == 'paired':
            # mirror.augment concatenates two equally long copies after the
            # outer split. Keep each copy's phase across its training windows.
            family = np.arange(len(fit)) >= len(fit)//2
            phase_options['mirrored'] = family[fit]
    m, audit = coupled.fit(train, prev[fit], data.time[fit], data.group[fit], **phase_options)
    dt = audit['calibrated_parameters']['dt']
    same = data.group[1:] == data.group[:-1]
    if not np.allclose(np.diff(data.time)[same], dt, rtol=1e-6, atol=1e-13):
        raise ValueError("Missing samples or inconsistent time step")
    if rotate:
        from .rotation import recalibrate
        m, audit['rotation'] = recalibrate(m, train, prev[fit], data.group[fit])
    older = coupled.reconstruct_older(m, history)
    if not np.array_equal(older[1:][same], prev[:-1][same]):
        raise ValueError("Reconstructed second lag conflicts with previous paths")
    return m, audit, fit


def select_trials(baseline, data, fraction, mode, persistence='off', mirror_phase='shared'):
    """Select a complete graph. Any nonzero internal X count disqualifies it."""
    report = dict(mode=mode, persistence=persistence, selected=None, trials=[])
    try:
        calibrated, audit, fit = _fit_ports(data, fraction, mode == 'rotation', mirror_phase)
    except (ValueError, np.linalg.LinAlgError) as exc:
        report['abstained'] = str(exc)
        return baseline, report
    report['calibration'] = audit

    def score(pred):
        mismatch = (data.y > 0) != (pred > 0)
        return dict(fit_x=int(mismatch[fit].sum()), check_x=int(mismatch[~fit].sum()),
                    s_errors=int((data.y != pred).sum()))

    candidates = [(None, baseline)]
    # Fixed budgets are paired experiments. A repeated path need not be
    # a fixed point, and the last trial still has to pass both X checks.
    depths = {'single': (1,), 'four': (4,), 'six': (6,)}
    for stages in depths.get(mode, (1, 2, 3)):
        graph = compile_trials(calibrated, data.names, data.channels, stages, persistence)
        graph['search'] = baseline['search']
        candidates.append((stages, graph))
    chosen, best = baseline, None
    for stages, model in candidates:
        one = score(predict(model, data.X))
        row = dict(stages=stages, nodes=model_cost(model), one_step=one)
        report['trials'].append(row)
        if one['fit_x'] or one['check_x']:
            continue
        feedback = row['feedback'] = score(recursive_predictions(model, data))
        if feedback['fit_x'] or feedback['check_x']:
            continue
        key = (max(one['s_errors'], feedback['s_errors']),
               one['s_errors']+feedback['s_errors'], row['nodes'])
        if best is None or key < best:
            chosen, best = model, key
            report['selected'] = stages
    if best is None:
        report['abstained'] = "No candidate met both internal X checks"
    return chosen, report
