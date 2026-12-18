"""Experimental gate-conditioned path fitting on a single training partition.

Pass one declared role interchange to fit_gate_paths(model, data, spec).
The caller owns any outer group split. No holdback is constructed here.
"""
import re

import numpy as np

from portswitch_sr.export import _graph
from portswitch_sr.physics import evaluate, predict
from portswitch_sr.search import permute


_BOOL = {'gt', 'pos', 'neg', 'not', 'and', 'or', 'signbit'}


def _exchange(names, spec, n):
    if (not isinstance(spec, dict) or not isinstance(spec.get('reverse'), (tuple, list))
            or len(spec['reverse']) != 1):
        raise ValueError('Declare one reversed port current')
    order = spec.get('channels')
    if (not isinstance(order, (tuple, list)) or len(order) != n
            or any(type(i) is not int for i in order)):
        raise ValueError('Expected an involutive one-based permutation')
    mapping, _ = permute(names, spec, n)
    if any(order[k-1] != j+1 for j, k in enumerate(order)):
        raise ValueError('Role exchange must be an involution')
    # permute emits an input name or multiplication by -1 for a reversed port.
    for name in names:
        first = mapping.get(name, name)
        source = first if isinstance(first, str) else first[2]
        second = mapping.get(source, source)
        original = second if isinstance(second, str) else second[2]
        if original != name or isinstance(first, str) != isinstance(second, str):
            raise ValueError('Exchanging the inputs twice must restore them')
    return mapping, np.array(order)-1, spec['reverse'][0]+'_prev'


def _split(values, states):
    """Require disjoint diode and IGBT intervals. Never cut through a tie."""
    a, b = values[states == 1], values[states == 2]
    if not len(a) or not len(b):
        return None
    increasing = bool(a.max() < b.min())
    lower, upper = (a, b) if increasing else (b, a)
    left, right = float(lower.max()), float(upper.min())
    if not left < right:
        return None
    cut = left*.5 + right*.5 if left < 0 < right else left + (right-left)*.5
    if not left <= cut < right:
        cut = left
    return dict(diode=len(a), igbt=len(b), left=left, right=right,
                threshold=cut, increasing=increasing)


def _on(rule, bindings):
    """Keep an explicit Boolean on factor when proven, else test the full state."""
    def resolve(term):
        return bindings.get(term, term) if isinstance(term, str) else term

    def matches(term, ops):
        return isinstance(term, (list, tuple)) and term[0] in ops

    expr = resolve(rule)
    if matches(expr, {'mul'}) and matches(resolve(expr[1]), _BOOL):
        factor = resolve(expr[2])
        if (matches(factor, {'add'}) and factor[1] == 1
                and matches(resolve(factor[2]), _BOOL)):
            return expr[1]
    return ['pos', rule]


def _trim(model):
    """Drop unused old path bindings while retaining checked inverse operations."""
    if 'bindings' not in model:
        return model
    live = set()

    def visit(expr):
        if isinstance(expr, str):
            live.add(expr)
        elif isinstance(expr, (tuple, list)):
            for child in expr[1:]:
                visit(child)

    for rule in model['rules']:
        visit(rule)
    kept = []
    for key, expr in reversed(model['bindings']):
        if key in live or _has_inverse(expr):
            kept.append([key, expr])
            visit(expr)
    return dict(model, bindings=kept[::-1])


def _has_inverse(expr):
    return isinstance(expr, (list, tuple)) and (
        expr[0] == 'inv' or any(map(_has_inverse, expr[1:])))


def _path(gate, current, cuts, on):
    # Dual comparisons avoid a redundant runtime negation. The gate inputs
    # are binary. A single conditional threshold suffices for equal slopes.
    prev = gate+'_prev'
    reverse = not isinstance(current, str)
    source = current[2] if reverse else current
    def test(cut, increasing):
        pred = ['gt', cut, source] if reverse else ['gt', source, cut]
        return pred if increasing else ['not', pred]

    low, high = [(-1 if reverse else 1)*v['threshold'] for v in cuts]
    first, second = [v['increasing'] for v in cuts]
    if first == second:
        choose = test(['where', prev, high, low], first)
    else:
        choose = ['where', prev, test(high, second), test(low, first)]
    return ['mul', on, ['add', 1, ['and', ['pos', gate], choose]]]


def fit_gate_paths(model, data, spec):
    """Return a model and a training report. Use Trace codes 0/1/2.

    Each swapped pair shares thresholds on its oriented previous port current,
    stratified by the previous gate. A change must reduce path disagreements
    without introducing any new training errors. The old on/off condition is
    retained. Models using prior state inputs abstain to avoid feedback drift.
    """
    n = len(data.channels)
    if (not len(data.X) or data.names != model['inputs'] or data.channels != model['channels']
            or data.channels != [f'S{i+1}' for i in range(n)]
            or data.y.shape != (len(data.X), n) or not np.isin(data.y, [0, 1, 2]).all()):
        raise ValueError('Expected a matching nonempty trace with states 0, 1 or 2')
    mapping, order, port = _exchange(data.names, spec, n)
    report = dict(port=port, accepted=0, pairs=[])
    nodes, _ = _graph(model)
    if any(op == 'input' and re.fullmatch(r's\d+_prev\d*', data.names[args[0]])
           for op, *args in nodes):
        return model, dict(report, abstained='state feedback')
    env = dict(zip(data.names, data.X.T))
    base = predict(model, data.X)
    flipped = np.column_stack([evaluate(mapping.get(k, k), env) for k in data.names])
    mirror = predict(model, flipped)[:, order]
    rules = list(model['rules'])
    bindings = dict(model.get('bindings', ()))
    for j, k in enumerate(order.tolist()):
        if j >= k:
            continue
        cols = [j, k]
        gates = [f'G{i+1}' for i in cols]
        old, dual = base[:, cols], mirror[:, cols]
        disagreements = int(np.count_nonzero(old != dual))
        info = dict(channels=[j+1, k+1], before=disagreements, accepted=False)
        report['pairs'].append(info)
        if not disagreements or np.any((old > 0) != (dual > 0)):
            continue
        if not all(g in env and g+'_prev' in env for g in gates):
            continue
        if not all(np.isin(env[g+s], [0, 1]).all() for g in gates for s in ('', '_prev')):
            raise ValueError('Expected binary gates')
        current = np.concatenate([env[port], flipped[:, data.names.index(port)]])
        truth = data.y[:, cols].T.reshape(-1)
        previous = np.concatenate([env[g+'_prev'] for g in gates])
        active = (truth != 0) & (np.concatenate([env[g] for g in gates]) > 0)
        cuts = []
        for status in (0, 1):
            use = active & (previous == status)
            cuts.append(_split(current[use], truth[use]))
        if None in cuts:
            continue
        trial = list(rules)
        for index, gate, signal in zip(cols, gates, [port, mapping[port]]):
            trial[index] = _path(gate, signal, cuts, _on(rules[index], bindings))
        proposal = dict(model, rules=trial)
        new = predict(proposal, data.X)[:, cols]
        back = predict(proposal, flipped)[:, order][:, cols]
        remaining = int(np.count_nonzero(new != back))
        added = int(np.count_nonzero((old == data.y[:, cols]) & (new != old)))
        info.update(cuts=cuts, after=remaining, added=added)
        if (added or remaining >= disagreements or np.any((old > 0) != (new > 0))
                or np.any((dual > 0) != (back > 0))):
            continue
        rules = trial
        info['accepted'] = True
        report['accepted'] += 1
    if not report['accepted']:
        return model, report
    return _trim(dict(model, rules=rules)), report
