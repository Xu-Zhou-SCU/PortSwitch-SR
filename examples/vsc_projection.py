"""Experimental three-phase modal projection on paired converter branches.

    python -m examples.vsc_projection model.json fit.npz new_directory

Use full-precision fitting groups only. The trial uses rounded line currents
as an alternative estimate in stable intervals. This can change predictions
and is not an algebraically exact rewrite or an online default.
"""

import argparse
from copy import deepcopy
from functools import reduce
import json
import math
from pathlib import Path
import sys

import numpy as np

from examples.choose_shared import shared
from portswitch_sr.dual_ports import fit_ports
from portswitch_sr.export import _graph
from portswitch_sr.physics import Trace
from portswitch_sr.search import permute


def fit_pairs(train, specs):
    """Discover directed pairs on both lags. No targets or sample indices enter."""
    n = len(train.channels)
    maps = [permute(train.names, spec, n)[0] for spec in specs]
    columns = dict(zip(train.names, train.X.T))
    info = fit_ports(columns, train.group, n, maps)
    if n != 6 or len(info['lines']) != 3 or len(info['dc']) != 1:
        raise ValueError('Expected three measured lines and six branches on a common DC bus')
    pairs = []
    for j, name in enumerate(info['lines']):
        hits = []
        for c, line in zip(info['C'], info['L']):
            sign = line[j]
            if abs(sign) == sum(map(abs, line)) == 1 and sorted(x for x in c if x) == [-1, 1]:
                hits.append((c.index(sign), c.index(-sign)))
        if len(hits) != 1:
            raise ValueError('Missing unique two-arm difference for ' + name)
        a, b = hits[0]
        if (b, a, 2) not in info['pairs'][name]:
            raise ValueError('Inconsistent current and voltage orientation')
        pairs.append([name, a, b])
    if sorted(i for _, a, b in pairs for i in (a, b)) != list(range(n)):
        raise ValueError('Expected disjoint pairs')
    for lag in ('_prev', '_prev2'):
        lines = np.column_stack([columns[k+lag] for k, _, _ in pairs])
        scale = np.abs(lines).max()
        if np.any(np.abs(lines.sum(axis=1)) > 1e-8*scale):
            raise ValueError('Line currents do not sum to zero')
    return pairs


def _sum(values):
    return reduce(lambda a, b: ['add', a, b], values)


def _balanced(line):
    """Distribute line imbalance in proportion to absolute current."""
    weights = [['abs', s] for s in line]
    total = _sum(weights)
    denom = ['where', ['gt', total, sys.float_info.min], total, 1.0]
    unit = ['mul', _sum(line), ['inv', denom]]
    return [['sub', s, ['mul', unit, w]] for s, w in zip(line, weights)]


def _switch(nodes, n):
    """Recognise the trained disjunction of all previous-state changes."""
    def changes(key):
        expr = nodes.get(key, [])
        if not expr:
            return []
        if expr[0] == 'or':
            return changes(expr[1]) + changes(expr[2])
        for op in ('pos', 'abs', 'sub'):
            if not expr or expr[0] != op:
                return []
            if op == 'sub':
                alt = nodes.get(expr[2], [])
                if alt and alt[0] == 'where' and alt[2] == 2:
                    return [expr[1]]
                return []
            expr = nodes.get(expr[1], [])
    expected = sorted('s%d_prev' % (j+1) for j in range(n))
    matches = [k for k, e in nodes.items() if e[0] == 'or' and sorted(changes(k)) == expected]
    if len(matches) != 1 or not any(e[:2] == ['where', matches[0]] for e in nodes.values()):
        raise ValueError('Cannot identify a shared state-change test')
    return matches[0]


def _references(x):
    if isinstance(x, list):
        for v in x[1:]:
            yield from _references(v)
    elif isinstance(x, str):
        yield x


def project_model(model, pairs, method='stable'):
    """Replace two paired modal dot products for each quantity and lag.

    Keep the original branch laws, underflow handling for state recovery,
    synchronous trials, final thresholds and device path selection.
    """
    if method not in ('stable', 'older', 'line', 'voltage'):
        raise ValueError('Unknown projection')
    if (len(model['channels']) != 6 or len(pairs) != 3 or
            len({k for k, _, _ in pairs}) != 3 or
            sorted(j for _, a, b in pairs for j in (a, b)) != list(range(6))):
        raise ValueError('Expected three disjoint pairs')
    _graph(model)
    m = deepcopy(model)
    nodes = dict(m.get('bindings', []))
    switch = _switch(nodes, len(m['channels']))

    def products(key):
        if not isinstance(key, str):
            return []
        node = nodes.get(key)
        if not node:
            return []
        if node[0] == 'mul' and isinstance(node[1], str) and isinstance(node[2], (int, float)):
            return [(node[1], node[2])]
        if node[0] == 'add':
            return products(node[1]) + products(node[2])
        return []

    replacements = {}
    for lag in ('_prev', '_prev2'):
        lines = [k+lag for k, _, _ in pairs]
        if not all(k in m['inputs'] for k in lines):
            raise ValueError('Missing measured lines')
        for stem in ('vce', 'ice'):
            if stem == 'ice' and method == 'voltage':
                continue
            names = [stem+str(j+1)+lag for j in range(len(m['channels']))]
            expected = ['recovered_'+k if 'recovered_'+k in nodes else k for k in names]
            diff = [['sub', names[a], names[b]] for _, a, b in pairs]
            values = diff
            if stem == 'ice':
                if method == 'older':
                    if lag == '_prev2':
                        values = _balanced(diff)
                else:
                    values = _balanced(lines)
                    if method == 'stable':
                        values = [['where', switch, u, v] for u, v in zip(diff, values)]
            found = 0
            for key, expr in nodes.items():
                if expr[0] != 'add':
                    continue
                terms = products(key)
                if len(terms) != len(expected) or set(dict(terms)) != set(expected):
                    continue
                weights = [dict(terms)[k] for k in expected]
                coef = [(weights[a]-weights[b])*.5 for _, a, b in pairs]
                if (any(abs(weights[a]+weights[b]) > 1e-12 for _, a, b in pairs) or
                        abs(math.fsum(coef)) > 1e-8):
                    raise ValueError('Modal weights are not antisymmetric and zero sum')
                mean = math.fsum(coef)/len(coef)
                replacements[key] = _sum([['mul', v, a-mean] for v, a in zip(values, coef)])
                found += 1
            if found != 2:
                raise ValueError('Expected exactly two modal products per lag and quantity')
    used = set(q for r in m['rules'] for q in _references(r))
    kept = []
    for key, expr in reversed(m['bindings']):
        if key in used:
            expr = replacements.get(key, expr)
            kept.append([key, expr])
            used.update(_references(expr))
    m['bindings'] = kept[::-1]
    _graph(m)
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('fit', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    model = json.loads(args.model.read_bytes())
    trace = Trace.read(args.fit)
    if trace.names != model['inputs'] or trace.channels != model['channels']:
        raise ValueError('Training schema does not match')
    pairs = fit_pairs(trace, model.get('search', {}).get('symmetries', []))
    trial = project_model(model, pairs)
    _, source, after = shared(trial)
    record = dict(method='stable', pairs=pairs, before=shared(model)[2], after=after)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, item in [('model', trial), ('experiment', record)]:
        (args.output / (name+'.json')).write_text(json.dumps(item, indent=2, allow_nan=False), 'utf8')
    (args.output/'model.c').write_bytes(source.encode('ascii'))


if __name__ == '__main__':
    main()
