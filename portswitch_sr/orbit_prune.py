"""Experimental training-only pruning of redundant Boolean operands.

A match on the observed traces, even with role exchanges, is empirical.
Never run this as an exact simplification of an already released model.
"""
import re

import numpy as np

from .export import _graph
from .physics import evaluate
from .simplify import simplify


_FLAGS = {'pos', 'neg', 'signbit', 'and', 'or', 'not', 'gt'}
_LEAF = {'literal', 'input'}
_SIGNAL = re.compile(r'(vce\d+|ice\d+|io\d*|Udcp\d+|Udcn\d+|udc)_prev\d*')


def validate_pruning(mode, symmetries):
    if mode not in ('off', 'orbit', 'shield'):
        raise ValueError('Expected prune_roles to be off, orbit or shield')
    if mode != 'off' and not symmetries:
        raise ValueError('prune_roles requires declared role maps')


def _ancestors(nodes, roots):
    live = set(roots)
    for i in range(len(nodes)-1, -1, -1):
        if i in live and nodes[i][0] not in _LEAF:
            live.update(nodes[i][1:])
    return live


def _contexts(data, maps, mode):
    """Use every supplied lag. A sign reversal acts before the rule is evaluated."""
    for start in range(0, len(data.X), 8192):
        native = dict(zip(data.names, data.X[start:start+8192].T))
        for dtype in ([None, np.float16, np.float32] if mode == 'shield' else [None]):
            env = native
            if dtype is not None:
                env = {k: a.astype(dtype).astype(float) if _SIGNAL.fullmatch(k) else a
                       for k, a in native.items()}
            for mapping in maps:
                yield [evaluate(mapping.get(key, key), env) for key in data.names]


def _filter(nodes, choices, columns):
    values = {}
    # Bound live storage by discarding each scalar after its final use.
    last = {}
    for i, node in enumerate(nodes):
        if node[0] not in _LEAF:
            last.update(dict.fromkeys(node[1:], i))
    for i, (op, *args) in enumerate(nodes):
        if op == 'input':
            v = columns[args[0]]
        elif op == 'literal':
            v = float(args[0])
        else:
            v = evaluate((op, *(str(j) for j in args)), {str(j): values[j] for j in args})
            if i in choices:
                valid = [j for j in choices[i] if np.all(v == values[j])]
                if valid:
                    choices[i] = valid
                else:
                    del choices[i]
            for j in set(args):
                if last[j] == i:
                    del values[j]
        if i in last:
            values[i] = v


def _project(model, nodes, roots, choices):
    redirects = {}
    support = []
    for i, (op, *args) in enumerate(nodes):
        if op in _LEAF:
            support.append(0)
            continue
        if i in choices:
            child = min(choices[i], key=lambda j: (support[j].bit_count(), j))
            redirects[i] = redirects.get(child, child)
            support.append(support[child])
        else:
            mask = 1 << i
            for j in args:
                mask |= support[j]
            support.append(mask)
    def link(i):
        return redirects.get(i, i)
    trial = [(op, *args) if op in _LEAF else (op, *map(link, args))
             for op, *args in nodes]
    outputs = list(map(link, roots))
    live = _ancestors(trial, outputs + [i for i, n in enumerate(nodes) if n[0] == 'inv'])
    used = set(model['inputs']) | set(model['channels'])
    names, bindings = {}, []
    for i, (op, *args) in enumerate(trial):
        if i not in live:
            continue
        if op == 'input':
            names[i] = model['inputs'][args[0]]
        elif op == 'literal':
            names[i] = float(args[0])
        else:
            name = 'orbit_' + str(i)
            while name in used:
                name += 'x'
            names[i] = name
            bindings.append([name, [op, *(names[j] for j in args)]])
    return dict(model, format='portswitch-sr/2', bindings=bindings,
                rules=[names[i] for i in outputs])


def prune(model, data, symmetries, mode):
    """Drop an operand only if its sibling matches in all training contexts."""
    from .search import permute
    validate_pruning(mode, symmetries)
    if mode == 'off':
        return model, {}
    if not len(data.X) or model['inputs'] != data.names or model['channels'] != data.channels:
        raise ValueError('Expected nonempty training inputs with matching schema')
    maps = [{}] + [permute(data.names, spec, len(data.channels))[0] for spec in symmetries]
    reduced = simplify(model)
    nodes, roots = _graph(reduced)
    protected = _ancestors(nodes, (i for i, n in enumerate(nodes) if n[0] == 'inv'))
    choices = {i: list(args) for i, (op, *args) in enumerate(nodes)
               if i not in protected and op in ('and', 'or')
               and all(nodes[j][0] in _FLAGS for j in args)}
    before = sum(n[0] not in _LEAF for n in nodes)
    report = dict(mode=mode, roles=len(maps), before=before, tested=len(choices),
                  after=before, matched=0)
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            for columns in _contexts(data, maps, mode):
                if not choices:
                    return model, report
                _filter(nodes, choices, columns)
    except (FloatingPointError, ValueError):
        return model, dict(report, abstained='invalid transformed input or intermediate')
    if not choices:
        return model, report
    trial = _project(reduced, nodes, roots, choices)
    after = sum(n[0] not in _LEAF for n in _graph(trial)[0])
    if after >= before:
        return model, report
    return trial, dict(report, matched=len(choices), after=after)
