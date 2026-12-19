"""Compress an exactly repeated four-stage solve in a compact C99 kernel.

The proof concerns the ordered scalar DAG, not agreement on sampled rows.
Only the state vector is updated. The original final projection, including
any history-dependent thresholds, runs once after the bounded recurrence.
"""
import re

from .compact import _kernel, _repeat, _tables
from .export import _graph


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _certify(model):
    _require(isinstance(model, dict) and type(model.get("stages")) is int
             and model["stages"] == 4, "Expected four synchronous trials")
    nodes, outputs = _graph(model)
    width = len(outputs)
    _require(len(set(outputs)) == width, "Aliased output roots")
    tables = _tables(nodes)
    match = _repeat(nodes, outputs, tables)
    _require(match is not None, "No compact fixed-point block")
    cut, end, pairs, carry = match
    roles = list(dict.fromkeys(j for axes, _ in tables.values() for j in axes
                               if nodes[j][0] == "where"))
    _require(len(roles) == 4 * width, "Expected four distinct state vectors")
    levels = [roles[i:i+width] for i in range(0, len(roles), width)]
    _require(pairs == list(zip(levels[0], levels[1])) and carry
             and max(levels[1]) == cut
             and len(set(carry.values())) == len(carry), "Ambiguous state boundary")
    _require(all(root > end for root in outputs), "Output escapes the final projection")
    lookup = {node: j for j, node in enumerate(nodes)}
    _require(len(lookup) == len(nodes), "Noncanonical scalar DAG")

    # A state-dependent prefix value cannot also escape into the tail.
    # A tail operand inside the omitted region needs an explicit carry.
    live = set(levels[0])
    for i, (op, *args) in enumerate(nodes[:cut+1]):
        if op not in ("literal", "input") and live.intersection(args):
            _require(i not in levels[0], "Initial states depend on each other")
            live.add(i)
    frontier = set()
    for op, *args in nodes[end+1:]:
        if op not in ("literal", "input"):
            _require(not live.intersection(args), "Escaping initial trial value")
            frontier.update(j for j in args if cut < j <= end)
    _require(frontier == set(carry) and set(carry.values()) <= live,
             "Incomplete final interface")

    # Substitute all roles simultaneously. Ordered operands and literal
    # spellings (including -0.0) are part of each exact interning key.
    # A missing image is allowed only for the final trial's replaced tail.
    checked = {j for j in live if nodes[j][0] == "inv"}
    copies = []
    cursor = cut + 1
    for stage in range(1, 4):
        remap = dict(zip(levels[0], levels[stage]))
        block = set()
        for i in sorted(live.difference(levels[0])):
            op, *args = nodes[i]
            target = lookup.get((op, *(remap.get(j, j) for j in args)))
            remap[i] = target
            if target is None:
                _require(stage == 3 and i not in checked, "Missing repeated operation")
                continue
            _require(target > cut, "Unexpected prefix alias")
            if target <= end:
                _require(target not in block, "Repeated operation alias")
                block.add(target)
        if stage < 3:
            _require([remap[i] for i in levels[1]] == levels[stage+1],
                     "Nonidentical state update")
            stop = max(levels[stage+1])
        else:
            _require(all(remap.get(source) == dest for dest, source in carry.items()),
                     "Final carry is not an exact substitution")
            stop = end
        _require(block == set(range(cursor, stop+1)), "Noncontiguous trial operations")
        # Every inverse, including an unused checked inverse, must have
        # exactly one corresponding node in each repeated region.
        _require({remap[i] for i in checked} == {j for j in block if nodes[j][0] == "inv"},
                 "Inverse guard does not repeat exactly")
        copies.append({str(k): v for k, v in remap.items() if v is not None})
        cursor = stop + 1

    count = sum(op not in ("input", "literal") for op, *_ in nodes)
    return dict(cut=cut, end=end, pairs=pairs, carry=carry, roles=levels,
                covered=end-cut, checked_aliases=3*len(checked), solves=4,
                operators=count, template_operators=count-(end-cut),
                substitutions=copies)


_DECL = re.compile(r"    const (double|int) ([bv]\d+) = (.+);")
_TAG = re.compile(r"\b[bv]\d+\b")


def _emit(src, cert):
    """Rewrite only the recognized typed-emitter dialect, or fail closed."""
    lines = src.split("\n")
    old = [f"v{a}" for a, _ in cert["pairs"]]
    new = [f"v{b}" for _, b in cert["pairs"]]
    carries = cert["carry"]
    decls = [f"    double pass{k};" for k in carries]
    start = lines.index(decls[0])
    test = start + len(decls)
    _require(lines[start:test] == decls, "Unrecognized carry declarations")
    guard = " && ".join(f"({a} == {b})" for a, b in zip(old, new))
    _require(lines[test] == f"    if ({guard}) {{" and lines.count("    } else {") == 1,
             "Unrecognized equality guard")
    other = lines.index("    } else {", test)
    stop = lines.index("    }", other)
    assign = lines[test+1:other]
    _require(assign == [f"        pass{k} = v{v};" for k, v in carries.items()],
             "Unexpected initial carry")
    _require(lines[stop-len(carries):stop] == [f"        pass{k} = v{k};" for k in carries],
             "Unexpected final carry")

    pre, body, seen = [], [], []
    active = set(old)
    for line in lines[:start]:
        match = _DECL.fullmatch(line)
        if match:
            kind, name, rhs = match.groups()
            dependent = active.intersection(_TAG.findall(rhs))
            if name in old:
                _require(kind == "double" and not dependent, "Bad initial register")
                seen.append(name)
                pre.append(line.replace("const double", "double", 1))
            elif dependent:
                active.add(name)
                body.append(line)
            else:
                pre.append(line)
        elif active.intersection(_TAG.findall(line)):
            _require(line.startswith("    if (!isfinite(") and line.endswith("return 1;"),
                     "Unrecognized side effect in repeated region")
            body.append(line)
        else:
            pre.append(line)
    _require(sorted(seen) == sorted(old) and set(new) <= active, "Missing state register")
    _require(all(f"v{v}" in active for v in carries.values()), "Non-repeated carry value")
    tail = lines[stop+1:]
    _require(not any(active.intersection(_TAG.findall(line)) for line in tail),
             "A repeated local escapes into the final projection")

    # Exact equality, including the sign of zero. NaNs cannot stop the loop.
    # Compute every next-state register before changing any current register.
    guard += " && " + " && ".join(f"(signbit({a}) == signbit({b}))" for a, b in zip(old, new))
    code = pre + decls + ["    for (int trial_i=0; ; ++trial_i) {"]
    code += ["    " + line for line in body]
    code += [f"        if (trial_i == 3 || ({guard})) {{"]
    code += ["    " + line for line in assign]
    code += ["            break;", "        }"]
    code += [f"        {a} = {b};" for a, b in zip(old, new)]
    code += ["    }"] + tail
    cert.update(pre_lines=len(pre), loop_lines=len(body), tail_lines=len(tail))
    return "\n".join(code)


def loop_kernel(model):
    """Return (C99 source, proof metadata) for an already simplified graph.

    The source retains the compact step and resistance ABI. Unsupported
    graphs raise ValueError. Use binary64 without fast math or contraction.
    Operator counts describe static structural sharing, not execution time.
    """
    try:
        cert = _certify(model)
        src, stats = _kernel(model)
        _require(stats["repeated_nodes"] == cert["covered"], "Compact proof changed")
        result = _emit(src, cert)
        cert.update(static_source=len(src), loop_source=len(result),
                    table_values=stats["coefficients"])
        return result, cert
    except (KeyError, TypeError, IndexError, RecursionError, ArithmeticError) as exc:
        raise ValueError("Unsupported four-stage graph or exporter layout") from exc
