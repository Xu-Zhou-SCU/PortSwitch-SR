"""Fold constant arithmetic around single-use literal selection trees."""
from collections import Counter
import math
import operator
from .export import _graph

_OP = {'mul': operator.mul, 'sub': operator.sub, 'add': operator.add}


def _cost(m):
    return sum(n[0] not in ('literal', 'input') for n in _graph(m)[0])


def fold_select(model):
    """Return the model and proof records. Assumes binary64 nearest-even.

    Only single-consumer literal choice trees can be replaced. The comparison
    operands, left/right order and signed literal zeros are preserved. Inverses
    stay live even if their values are otherwise discarded.
    """
    nodes, outputs = _graph(model)
    uses = Counter(outputs)
    for op, *args in nodes:
        if op not in ('literal', 'input'):
            uses.update(args)
    mapped, bindings, proofs = [], [], []
    reserved = set(model['inputs']) | set(model['channels'])
    live = set()

    def expand(i, op, constant, left, depth=0):
        kind, *args = nodes[i]
        if kind == 'literal':
            v = float(args[0])
            x, y = (constant, v) if left else (v, constant)
            z = _OP[op](x, y)
            if not math.isfinite(z):
                raise ValueError
            return z, [(x.hex(), op, y.hex(), z.hex())]
        if kind != 'where' or uses[i] != 1 or depth >= 8:
            raise ValueError
        t, ts = expand(args[1], op, constant, left, depth+1)
        f, fs = expand(args[2], op, constant, left, depth+1)
        return ['where', mapped[args[0]], t, f], ts + fs

    for i, (op, *args) in enumerate(nodes):
        if op == 'literal':
            mapped.append(float(args[0]))
            continue
        if op == 'input':
            mapped.append(model['inputs'][args[0]])
            continue
        expr = [op, *(mapped[j] for j in args)]
        if op in _OP:
            for side in (0, 1):
                c, tree = args[side], args[1-side]
                if nodes[c][0] != 'literal' or nodes[tree][0] != 'where':
                    continue
                try:
                    expr, proof = expand(tree, op, float(nodes[c][1]), side == 0)
                except (OverflowError, ValueError):
                    continue
                proofs.append(dict(root=i, op=op, tree=tree, products=proof))
                break
        key = 'portfold_' + str(i)
        while key in reserved:
            key += 'x'
        bindings.append([key, expr])
        mapped.append(key)
        if op == 'inv':
            live.add(key)
    if not proofs:
        return model, []

    def include(x):
        if isinstance(x, str):
            live.add(x)
        elif isinstance(x, list):
            for y in x[1:]:
                include(y)

    rules = [mapped[i] for i in outputs]
    for x in rules:
        include(x)
    for key, expr in reversed(bindings):
        if key in live:
            include(expr)
    kept = [pair for pair in bindings if pair[0] in live]
    result = dict(model, format='portswitch-sr/2', bindings=kept, rules=rules)
    if _cost(result) >= _cost(model):
        return model, []
    return result, proofs
