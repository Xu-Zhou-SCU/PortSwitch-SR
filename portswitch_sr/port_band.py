"""Learn a mirrored diode-current interval from a training partition only.

An optional path refinement after fitting. No on/off condition is fitted.
The exchange specification must reverse exactly one current port. A match
on quantized training histories is empirical, not a circuit identity.
"""
import re

import numpy as np

from portswitch_sr.export import _graph
from portswitch_sr.gate_path import _exchange, _on, _trim
from portswitch_sr.physics import evaluate, predict


_SIGNAL = re.compile(r'(vce\d+|ice\d+|io\d*|Udcp\d+|Udcn\d+|udc)_prev\d*')


def _views(model, data, mapping, order):
    fields = [i for i, name in enumerate(data.names) if _SIGNAL.fullmatch(name)]
    for fmt in (None, np.float32, np.float16):
        x = np.array(data.X, dtype=float, copy=True)
        if fmt is not None:
            x[:, fields] = x[:, fields].astype(fmt).astype(float)
        env = dict(zip(data.names, x.T))
        dual = np.column_stack([evaluate(mapping.get(k, k), env) for k in data.names])
        yield x, dual, predict(model, x), predict(model, dual)[:, order]


def _midpoint(a, b):
    return a*.5 + b*.5 if a < 0 < b else a+(b-a)*.5


def _interval(u, y):
    diode, igbt = u[y == 1], u[y == 2]
    if not len(diode):
        return None
    d0, d1 = float(diode.min()), float(diode.max())
    lower, upper = igbt[igbt < d0], igbt[igbt > d1]
    if not len(lower) or not len(upper):
        return None
    a, b = float(lower.max()), float(upper.min())
    lo, hi = _midpoint(a, d0), _midpoint(d1, b)
    # When endpoints are adjacent floats the open interval must still
    # include the supported diode endpoints and exclude the exterior IGBTs.
    if not a <= lo < d0:
        lo = a
    if not d1 < hi <= b:
        hi = b
    return dict(low=lo, high=hi, diode_min=d0, diode_max=d1,
                below=a, above=b, interior_igbt=len(igbt)-len(lower)-len(upper))


def _rule(gate, signal, condition, band):
    lo, hi = band['low'], band['high']
    if not isinstance(signal, str):
        # _exchange represents reversal as ('mul', -1., source).
        signal, lo, hi = signal[2], -hi, -lo
    diode = ['and', ['gt', signal, lo], ['gt', hi, signal]]
    transistor = ['and', ['pos', gate], ['not', diode]]
    return ['mul', condition, ['add', 1, transistor]]


def fit_port_bands(model, data, spec):
    """Return a model and an audit report for one complete training split.

    A pair needs a strict improvement on at least one precision, no new
    state errors, and no additional exchange disagreements on any precision.
    Models using prior states abstain to prevent feedback from perturbing X.
    Supply a Trace with 0/1/2 states, not signed labels from the NPZ file.
    """
    n = len(data.channels)
    if (not n or not len(data.X) or data.names != model['inputs']
            or data.channels != model['channels']
            or data.channels != [f'S{i+1}' for i in range(n)]
            or data.X.shape != (len(data.X), len(data.names))
            or not np.isfinite(data.X).all()
            or data.y.shape != (len(data.X), n) or not np.isin(data.y, [0, 1, 2]).all()):
        raise ValueError('Expected a finite matching training trace with state codes 0, 1 or 2')
    mapping, order, port = _exchange(data.names, spec, n)
    report = dict(port=port, accepted=0, views=['original', 'fp32', 'fp16'], pairs=[])
    nodes, _ = _graph(model)
    if any(op == 'input' and re.fullmatch(r's\d+_prev\d*', data.names[args[0]])
           for op, *args in nodes):
        return model, dict(report, abstained='state feedback')
    for i, name in enumerate(data.names):
        if re.fullmatch(r'G\d+', name) and not np.isin(data.X[:, i], [0, 1]).all():
            raise ValueError('Expected binary current gates')
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            views = list(_views(model, data, mapping, order))
    except (FloatingPointError, ValueError):
        return model, dict(report, abstained='invalid projected input or evaluation')
    rules, bindings = list(model['rules']), dict(model.get('bindings', ()))
    p = data.names.index(port)
    for j, k in enumerate(order.tolist()):
        if j >= k:
            continue
        cols = [j, k]
        gates = [f'G{i+1}' for i in cols]
        if not all(name in data.names for name in gates):
            continue
        info = dict(channels=[j+1, k+1], accepted=False)
        report['pairs'].append(info)
        if any(np.any((base[:, cols] > 0) != (mirror[:, cols] > 0))
               for _, _, base, mirror in views):
            continue
        eligible = (data.y[:, cols] > 0) & (data.X[:, [data.names.index(g) for g in gates]] > 0)
        truth = data.y[:, cols][eligible]
        amps = np.concatenate([np.column_stack((a[:, p], b[:, p]))[eligible]
                               for a, b, _, _ in views])
        band = _interval(amps, np.tile(truth, len(views)))
        if band is None:
            continue
        info.update(band=band, measurements=len(truth), checks=[])
        proposal = list(rules)
        for index, gate, signal in zip(cols, gates, [port, mapping[port]]):
            proposal[index] = _rule(gate, signal, _on(rules[index], bindings), band)
        trial = dict(model, rules=proposal)
        accepted, fixed = True, 0
        for a, b, base, mirror in views:
            old, dual = base[:, cols], mirror[:, cols]
            new = predict(trial, a)[:, cols]
            back = predict(trial, b)[:, order][:, cols]
            before = int(np.count_nonzero(old != dual))
            after = int(np.count_nonzero(new != back))
            gained = int(np.count_nonzero((old != data.y[:, cols]) & (new == data.y[:, cols])))
            added = int(np.count_nonzero((old == data.y[:, cols]) & (new != old)))
            info['checks'].append(dict(fixed=gained, added=added, before=before, after=after))
            if (added or after > before or np.any((old > 0) != (new > 0))
                    or np.any((dual > 0) != (back > 0))):
                accepted = False
            fixed += gained
        if accepted and fixed:
            rules = proposal
            report['accepted'] += 1
            info['accepted'] = True
    if not report['accepted']:
        return model, report
    return _trim(dict(model, rules=rules)), report
