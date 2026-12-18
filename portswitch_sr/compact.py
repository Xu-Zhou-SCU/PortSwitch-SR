"""Typed C emitter with finite partial evaluation of paired state coefficients.

All data-dependent expressions retain the original association and binary64
precision. No sample, learned label or topology name enters the optimizer.
"""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import math
import operator

from .export import _graph, _c_end, export
from .simplify import simplify


def _tables(nodes, *, wide=False):
    """Fold finite coefficients over pairs, or up to six roles in a repeated solve.

    First-use order makes the same coefficient table shareable across
    permutations of state IDs. Arithmetic operands keep their original order.
    """
    budget = 65536
    values = {}
    arithmetic = {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul}
    for k, (op, *args) in enumerate(nodes):
        if op == 'literal':
            values[k] = ((), (float(args[0]),))
        elif op == 'where':
            test, hi, alt = args
            t, b = nodes[test], nodes[alt]
            if t[0] != 'gt' or b[0] != 'where' or b[1] != t[1]:
                continue
            if nodes[t[2]] != ('literal', '1.5'):
                continue
            leaves = (b[3], b[2], hi)
            if all(nodes[q][0] == 'literal' for q in leaves):
                values[k] = ((b[1],), tuple(float(nodes[q][1]) for q in leaves))
        elif (op in arithmetic or op == 'inv') and all(j in values for j in args):
            axes = (s for j in args for s in values[j][0])
            roles = tuple(dict.fromkeys(axes)) if wide else tuple(sorted(set(axes)))
            if not 1 <= len(roles) <= (6 if wide else 2):
                continue
            if len(roles) > 2:
                budget -= 3**len(roles)
                if budget < 0:
                    return _tables(nodes)
            result = []
            for code in product(range(3), repeat=len(roles)):
                row = []
                for j in args:
                    axes, data = values[j]
                    index = 0
                    for a in axes:
                        index = 3*index + code[roles.index(a)]
                    row.append(data[index])
                if op == 'inv':
                    if not row[0] > 0:
                        break
                    value = 1.0 / row[0]
                else:
                    value = arithmetic[op](*row)
                if not math.isfinite(value):
                    break
                result.append(value)
            else:
                values[k] = (roles, tuple(result))
    if wide:
        # Avoid storing large extra tables for a single literal scale or offset.
        for i in tuple(values):
            op, *args = nodes[i]
            if (len(values[i][0]) > 2 and op in arithmetic
                    and any(nodes[j][0] == 'literal' for j in args)):
                del values[i]
    return {k: val for k, val in values.items() if val[0]}


def _repeat(nodes, outputs, static):
    """Prove which part of the graph is redundant on a state fixed point.

    Candidate pairs are heuristic. A pair is substituted only under a runtime
    equality guard. Every skipped operation must then intern to an earlier
    instruction with identical ordered arguments. The final projection stays.
    """
    roles = list(dict.fromkeys(a for axes, _ in static.values() for a in axes
                               if nodes[a][0] == 'where'))
    width = len(outputs)
    if not 1 <= width <= 32 or len(roles) < 3*width:
        return
    prev, new = roles[:width], roles[width:2*width]
    cut = max(new)
    if max(prev) >= min(new):
        return
    # Only threshold and Boolean-selector uses are insensitive to signed zero.
    for op, *args in nodes:
        if op in ('literal', 'input'):
            continue
        for pos, j in enumerate(args):
            if j in new and not (op == 'gt' or (op == 'where' and pos == 0)):
                return
    index = {node: k for k, node in enumerate(nodes[:cut+1])}
    alias = dict(zip(new, prev))
    for i in range(cut+1, len(nodes)):
        op, *args = nodes[i]
        if op in ('input', 'literal'):
            break
        original = index.get((op, *(alias.get(k, k) for k in args)))
        if original is None:
            break
        alias[i] = alias.get(original, original)
    end = max(alias)
    if end-cut < 64 or end+1 == len(nodes):
        return
    outside = set(outputs)
    for i in range(end+1, len(nodes)):
        if nodes[i][0] not in ('input', 'literal'):
            outside.update(static[i][0] if i in static else nodes[i][1:])
    carry = {k: alias[k] for k in sorted(outside) if cut < k <= end}
    # Disallow accidental substitution of an output state with a different zero sign.
    if any(k in new for k in outputs):
        return
    return cut, end, list(zip(prev, new)), carry


def _kernel(model, tables=True, lazy=True, fixed=True, *, short_first=False, coded=False, wide=False):
    nodes, outputs = _graph(model)
    static = _tables(nodes, wide=wide) if tables else {}
    # A checked inverse cannot disappear unless every ternary input has
    # already passed the same positive-denominator check.
    repeat = _repeat(nodes, outputs, static) if fixed else None
    needed = Counter(outputs)
    if repeat:
        cut, end, pairs, carry = repeat
        needed.update(k for pair in pairs for k in pair)
        needed.update(carry.values())
    for i, (op, *_) in enumerate(nodes):
        if op == 'inv' and i not in static:
            needed[i] += 1
    for i in reversed(range(len(nodes))):
        if needed[i] and nodes[i][0] not in ('input', 'literal'):
            deps = static[i][0] if i in static else nodes[i][1:]
            needed.update(deps)
            if nodes[i][0] == 'inv' and i not in static:
                needed.update(deps)
    if repeat:
        # Some graphs contain unused bindings. A symbolic match may cross
        # an unused output, in which case the ordinary evaluator is sufficient.
        if any(needed[k] == 0 for k in carry):
            return _kernel(model, tables=tables, lazy=lazy, fixed=False, short_first=short_first, coded=coded)
    scalars, flags, arrays, keys, body = {}, {}, {}, {}, []
    def test(j):
        return flags.get(j, '(' + scalars[j] + ' > 0.5)')
    def number(j):
        return ('(double)(' + flags[j] + ')') if j in flags else scalars[j]
    role_count = 0
    def key(j):
        nonlocal role_count
        if j not in keys:
            role_count += 1
            v = number(j)
            body.append(f'    const int b{j} = ({v} > 0.5) + ({v} > 1.5);')
            keys[j] = f'b{j}'
        return keys[j]
    # States are exact integers in {0, 1, 2}. They are not predicates.
    states = set()
    checked_states = set()
    # A comparison against a nonfinite difference needs the original logic.
    finite = set()
    if wide:
        for t, (op, *a) in enumerate(nodes):
            if (op in ('input', 'literal', 'pos', 'neg', 'gt', 'not', 'and', 'or', 'signbit')
                    or (op == 'where' and a[1] in finite and a[2] in finite)):
                finite.add(t)

    def accessible(j):
        return j in scalars and not (repeat and cut < j <= end and i > end and j not in carry)

    signs = dict(add='+', sub='-', mul='*')
    for i, (op, *args) in enumerate(nodes):
        if repeat and i == cut+1:
            guard = ' && '.join(f'({number(a)} == {number(b)})' for a, b in pairs)
            # A match may map the next identical block back to the first.
            # In that case its outputs must retain the polarity of zero if
            # any downstream rule can observe sign bits.
            if any(node[0] == 'signbit' for node in nodes[cut+1:]):
                guard += ''.join(f' && (signbit({number(a)}) == signbit({number(b)}))'
                                 for a, b in pairs)
            guard_start = len(body)
            old_keys = keys.copy()
        if repeat and i == end+1:
            branch = body[guard_start:]
            del body[guard_start:]
            keys = old_keys
            for k in carry:
                ctype = 'int' if k in flags else 'double'
                body.append(f'    {ctype} pass{k};')
            body.append(f'    if ({guard}) {{')
            for k, source in carry.items():
                body.append(f'        pass{k} = {scalars[source]};')
            body.append('    } else {')
            body.extend('    '+line for line in branch)
            for k in carry:
                body.append(f'        pass{k} = {scalars[k]};')
                scalars[k] = f'pass{k}'
                if k in flags:
                    flags[k] = scalars[k]
            body.append('    }')
        if not needed[i]:
            continue
        is_bool = False
        if i in static:
            axes, data = static[i]
            # Text keys retain the sign of zero. Normal float tuple equality would not.
            constants = tuple(map(repr, data))
            name = arrays.setdefault(constants, 'lut'+str(len(arrays)))
            index = key(axes[0])
            if wide:
                for axis in axes[1:]:
                    index = '(3*' + index + '+' + key(axis) + ')'
            elif len(axes) == 2:
                index = '3*' + index + '+' + key(axes[1])
            e = f'{name}[{index}]'
        elif op == 'input':
            scalars[i] = f'x[{args[0]}]'
            continue
        elif op == 'literal':
            scalars[i] = '('+args[0]+')'
            continue
        elif coded and op == 'where' and args[1] in flags and args[2] in flags:
            e = f'({test(args[0])} ? {flags[args[1]]} : {flags[args[2]]})'
            is_bool = True
        elif op in signs:
            e = f'({number(args[0])} {signs[op]} {number(args[1])})'
            if coded and not repeat and i in outputs and needed[i] == 1:
                # Only a terminal state may bypass the general double validation.
                a, b = args if args[0] in flags else reversed(args)
                if op == 'add' and a in flags and b in flags:
                    e = f'({flags[a]} + {flags[b]})'
                    states.add(i)
                elif op == 'mul' and a in flags and nodes[b][0] == 'add':
                    u, v = nodes[b][1:]
                    if u in flags:
                        u, v = v, u
                    if nodes[u] == ('literal', '1.0') and v in flags:
                        e = f'({flags[a]} ? (1 + {flags[v]}) : 0)'
                        states.add(i)
        elif op == 'abs':
            e = f'fabs({number(args[0])})'
        elif op == 'inv':
            a = number(args[0])
            body.append(f'    if (!isfinite({a}) || {a} <= 0.) return 1;')
            e = f'(1.0 / {a})'
        elif (wide and op == 'where' and i in outputs and needed[i] == 1
              and (not repeat or i > end)
              and nodes[args[1]] == ('literal', '1.0') and nodes[args[2]][0] == 'where'
              and args[2] not in static and needed[args[2]] == 1
              and nodes[nodes[args[2]][3]] == ('literal', '0.0')
              and all(accessible(k) for k in nodes[args[2]][1:])):
            # Validate only the selected numeric leaf of where(c,1,where(d,u,0)).
            # For an invalid u, the sentinel is checked before storing the state.
            _, cond, leaf, _ = nodes[args[2]]
            u = number(leaf)
            val = f'({u} == 2 ? 2 : {u} == 0 ? 0 : {u} == 1 ? 1 : -1)'
            e = f'({test(args[0])} ? 1 : ({test(cond)} ? {val} : 0))'
            states.add(i)
            checked_states.add(i)
        elif op == 'where':
            e = f'({test(args[0])} ? {number(args[1])} : {number(args[2])})'
        else:
            is_bool = True
            a = args[0]
            if op == 'not':
                e = f'(!{flags[a]})' if a in flags else f'({number(a)} <= 0.5)'
            elif op in ('and', 'or'):
                join = ('&&' if op == 'and' else '||') if lazy else ('&' if op == 'and' else '|')
                left, right = test(a), test(args[1])
                # Only reorder two pure predicate evaluations. Inverses are
                # still materialized and checked before use, even on a veto.
                if short_first and len(right) < len(left):
                    left, right = right, left
                e = f'({left} {join} {right})'
            elif op == 'signbit':
                e = f'(signbit({number(a)}) != 0)'
            elif op == 'gt':
                if coded and a in flags and args[1] in flags:
                    e = f'({flags[a]} && !{flags[args[1]]})'
                else:
                    e = f'({number(a)} > {number(args[1])})'
            elif (wide and op == 'pos' and nodes[a][0] == 'abs'
                  and nodes[nodes[a][1]][0] == 'sub'
                  and all(j in finite and accessible(j) for j in nodes[nodes[a][1]][1:])):
                # Two finite binary64 numbers differ iff abs(x-y) is positive.
                u, v = nodes[nodes[a][1]][1:]
                e = f'({number(u)} != {number(v)})'
            elif op in ('pos', 'neg'):
                sign = '>' if op == 'pos' else '<'
                e = f'({number(a)} {sign} 0.0)'
            else:
                raise ValueError(op)
        if needed[i] > 1 or len(e) > (2048 if short_first else 175) or i in outputs or op == 'inv':
            typename = 'int' if is_bool or i in states else 'double'
            body.append(f'    const {typename} v{i} = {e};')
            e = f'v{i}'
        scalars[i] = e
        if is_bool:
            flags[i] = e
    # Keep the validated public input, state and resistance ABI.
    lines = ["#include <math.h>", "#include <float.h>"]
    count = len(model['inputs'])
    if 8 <= count <= 96:
        lines.extend(['#if ' + _SSE2, '#include <emmintrin.h>', '#endif'])
    lines.extend(["#ifdef __cplusplus", 'extern "C" {', "#endif",
                  f"/* {count} input values and {len(outputs)} states in rules.csv order. */",
                  "int step(const double *x, int *s) {",
                  "    if (!x || !s) return 1;"])
    lines.extend(_input_check(count))
    for data, name in arrays.items():
        rows = [', '.join(data[j:j+12]) for j in range(0, len(data), 12)]
        lines.append('    static const double '+name+'[] = {'+',\n        '.join(rows)+'};')
    lines.extend(body)
    for j, idx in enumerate(outputs):
        v = scalars[idx]
        if idx in checked_states:
            lines.append(f'    if ({v} < 0) return 1;')
        elif idx not in flags and idx not in states:
            lines.append(f'    if ({v} != 0 && {v} != 1 && {v} != 2) return 1;')
        lines.append(f'    s[{j}] = (int){v};')
    lines.extend(_c_end(len(outputs)))
    stats = dict(repeated_nodes=end-cut if repeat else 0, ternary_roles=role_count,
                 tables=len(arrays), coefficients=sum(len(t) for t in arrays))
    return '\n'.join(lines), stats


def _pack_shared(model):
    """Keep named expressions for shared nodes, inverses and long chains."""
    nodes, outputs = _graph(model)
    uses = Counter(outputs)
    for op, *args in nodes:
        if op not in ('literal', 'input'):
            uses.update(args)
    reserved = set(model['inputs']) | set(model['channels'])
    values, heights, bindings = [], [], []
    for j, (op, *args) in enumerate(nodes):
        height = 0
        if op == 'input':
            value = model['inputs'][args[0]]
        elif op == 'literal':
            value = float(args[0])
        else:
            value = [op, *(values[k] for k in args)]
            height = 1 + max(heights[k] for k in args)
            if uses[j] > 1 or op == 'inv' or height >= 32:
                name = f'shared_{len(bindings)}'
                while name in reserved:
                    name += 'x'
                reserved.add(name)
                bindings.append([name, value])
                value, height = name, 0
        heights.append(height)
        values.append(value)
    return dict(model, format='portswitch-sr/2', bindings=bindings,
                rules=[values[k] for k in outputs])


_SSE2 = ('!defined(PORTSWITCH_SCALAR_CHECK) && '
         '(defined(__SSE2__) || defined(_M_X64))')


def _input_check(count):
    """Check every input, including unused columns, without padding or overread."""
    lines = []
    vector = 8 <= count <= 96
    if vector:
        lines.extend(['#if ' + _SSE2, '    const __m128d sign_mask = _mm_set1_pd(-0.0);',
                      '    const __m128d limit = _mm_set1_pd(DBL_MAX);',
                      '    __m128d bad0 = _mm_setzero_pd(), bad1 = _mm_setzero_pd();'])
        # Compare unordered as well as greater than DBL_MAX. Two independent
        # reductions avoid serializing every pair of inputs on a single mask.
        for j in range(count // 2):
            mask = 'bad' + str(j % 2)
            pair = f'_mm_andnot_pd(sign_mask, _mm_loadu_pd(x+{2*j}))'
            lines.append(f'    {mask} = _mm_or_pd({mask}, _mm_cmpnle_pd({pair}, limit));')
        lines.append('    if (_mm_movemask_pd(_mm_or_pd(bad0, bad1))) return 1;')
        if count % 2:
            lines.append(f'    if (!(fabs(x[{count-1}]) <= DBL_MAX)) return 1;')
        lines.append('#else')
    lines.append('    int invalid = 0;')
    bulk = count - count % 4
    for start, stop in ((0, bulk), (bulk, count)):
        if stop > start:
            lines.append(f"    for (int i={start}; i<{stop}; ++i) invalid |= !(fabs(x[i]) <= DBL_MAX);")
    lines.append("    if (invalid) return 1;")
    if vector:
        lines.append('#endif')
    return lines


def _folded_kernel(model, source, report):
    from .literal_select import fold_select
    folded, proof = fold_select(model)
    if not proof:
        return model, source, report
    repeated = report['repeated_nodes']
    removed = 0
    if repeated:
        nodes, outputs = _graph(model)
        match = _repeat(nodes, outputs, _tables(nodes, wide=True))
        if not match or match[1]-match[0] != repeated:
            return model, source, report
        removed = sum(match[0] < item['root'] <= match[1] for item in proof)
    for candidate in (_pack_shared(folded), folded):
        code, info = _kernel(candidate, coded=True, wide=bool(repeated),
                             short_first=not repeated)
        # Count only roots actually folded inside the original repeated segment.
        if repeated and (not info['repeated_nodes'] or
                         info['repeated_nodes'] + removed < repeated or
                         info['coefficients'] > 4096):
            continue
        return candidate, code, dict(info, literal_folds=len(proof), folded_repeats=removed)
    return model, source, report


def factored_kernel(reduced):
    """Try Boolean sharing and preserve any proven fixed-point shortcuts."""
    from .boolean_reuse import reuse_booleans
    from .logic_cones import reduce_cones
    prior, initial = _kernel(reduced)
    candidate = reuse_booleans(reduced)
    if candidate is not reduced:
        packed = _pack_shared(candidate)
        for model in (packed, candidate):
            source, info = _kernel(model, short_first=not initial['repeated_nodes'])
            if info['repeated_nodes'] >= initial['repeated_nodes']:
                reduced, prior, initial = model, source, info
                break
    # Test all assignments of small predicate subgraphs. Packing may change
    # evaluation order, so recheck the existing fixed-point shortcut.
    smaller = reduce_cones(reduced, levels=5)
    if smaller is not reduced:
        for model in (_pack_shared(smaller), smaller):
            source, info = _kernel(model, short_first=not initial['repeated_nodes'], coded=True)
            if info['repeated_nodes'] >= initial['repeated_nodes']:
                reduced, prior, initial = model, source, info
                break

    from .signed_orders import share_polarity
    from .branch_facts import restrict_branches
    candidate = restrict_branches(share_polarity(reduced))
    if candidate is not reduced:
        for model in (_pack_shared(candidate), candidate):
            source, info = _kernel(model, short_first=not initial['repeated_nodes'], coded=True)
            if info['repeated_nodes'] >= initial['repeated_nodes']:
                reduced, prior, initial = model, source, info
                break

    if initial['repeated_nodes']:
        source, info = _kernel(reduced, coded=True, wide=True)
        if (info['repeated_nodes'] >= initial['repeated_nodes']
                and info['coefficients'] <= 4096):
            return _folded_kernel(reduced, source, info)
    return _folded_kernel(reduced, prior, initial)


def compact_export(model, directory, *, factor=False):
    """Create a new directory with an exact scalar model and native kernels."""
    directory = Path(directory)
    reduced = simplify(model)
    if factor:
        reduced, source, report = factored_kernel(reduced)
    else:
        source, report = _kernel(reduced)
    def size(m):
        nodes, _ = _graph(m)
        return sum(t[0] not in ('input', 'literal') for t in nodes)
    report.update(before=size(model), after=size(reduced))
    directory.mkdir(parents=True, exist_ok=False)
    for name, obj in [('model.json', reduced), ('complexity.json', report)]:
        with (directory/name).open('x', encoding='utf8') as f:
            json.dump(obj, f, allow_nan=False, ensure_ascii=False, indent=2)
    # All backends use the same simplified model. The two native dialects
    # use the specialized evaluator instead of scalar double-valued logic.
    export(reduced, directory, c_source=source)
    with (directory/'model.cpp').open('x', encoding='ascii') as f:
        f.write(source)
    return report
