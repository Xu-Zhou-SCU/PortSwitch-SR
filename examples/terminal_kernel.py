"""Export a C99 recurrence that carries the final trial voltages directly.

Run from the repository root with a fresh output filename, for example

    python -m examples.terminal_kernel desktop/models17/VSC.json terminal.c

The CLI simplifies the supplied model and prints the proof metadata as JSON.
The Python API accepts an already simplified model. Use binary64, no fast
math and no floating-point contraction when compiling the generated source.
"""
import argparse
import json
from pathlib import Path
import re

from portswitch_sr.export import _graph
from portswitch_sr.loop_kernel import loop_kernel
from portswitch_sr.simplify import simplify


_LOCAL = re.compile(r"\b(?:v|pass)\d+\b")
_DECL = re.compile(r"    const (double|int) (v\d+) = (.+);")


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _voltage(nodes, root):
    """Recover the same scalar operand from both strict comparisons."""
    op, *args = nodes[root]
    _require(op == "where", "Expected an ordered state projection")
    low, diode, rest = args
    _require(nodes[diode] == ("literal", "1.0") and nodes[rest][0] == "where",
             "Expected a diode branch and a controlled branch")
    _, high, _, off = nodes[rest]
    _require(nodes[off] == ("literal", "0.0")
             and nodes[low][0] == nodes[high][0] == "gt"
             and nodes[low][2] == nodes[high][1],
             "Expected two strict tests of the same voltage")
    return nodes[low][2]


def _proof(model, cert):
    nodes, roots = _graph(model)
    first = [_voltage(nodes, k) for k in cert["roles"][1]]
    final = [_voltage(nodes, k) for k in roots]
    # Ordered substitution identifies the final operand. Role order can
    # differ from public output order. Duplicate images must be rejected.
    images = cert["substitutions"][2]
    inverse = {images.get(str(j)): j for j in first}
    _require(len(inverse) == len(roots) == len(set(final))
             and set(inverse) == set(final), "Incomplete voltage correspondence")
    aliases = {k: inverse[k] for k in final}
    _require(all(nodes[j][0] in ("add", "sub", "mul") for j in first),
             "Expected scalar arithmetic voltages")
    # Only arithmetic inside a proven terminal cone may be removed.
    # Check through inline expressions as well as named locals. Stop at
    # the exact carry boundary or at an invariant prefix operand.
    allowed = set()
    pending = list(final)
    while pending:
        j = pending.pop()
        if j in allowed or j <= cert["cut"]:
            continue
        if j <= cert["end"]:
            _require(j in cert["carry"], "Untracked terminal dependency")
            continue
        op, *args = nodes[j]
        if op in ("input", "literal"):
            continue
        _require(op in ("add", "sub", "mul"), "Non-arithmetic terminal cone")
        allowed.add(j)
        pending.extend(args)
    return aliases, allowed


def _emit(source, cert, aliases, allowed):
    """Rewrite only the checked interface of the compact loop emitter."""
    start = "    for (int trial_i=0; ; ++trial_i) {"
    _require(source.count(start) == 1, "Unknown loop boundary")
    before, _, after = source.partition(start)
    body, end, tail = after.partition("\n    }\n")
    _require(end and body.count("            break;") == 1,
             "Unknown terminal branch")
    declarations = "".join(f"    double pass{k};\n" for k in cert["carry"])
    assignments = "".join(f"            pass{k} = v{v};\n" for k, v in cert["carry"].items())
    _require(before.endswith(declarations) and body.count(assignments) == 1
             and assignments + "            break;" in body,
             "Unexpected terminal register layout")
    _require(all(body.count(f"        const double v{j} = ") == 1
                 and body.index(f"        const double v{j} = ") < body.index(assignments)
                 for j in aliases.values()), "Missing trial voltage")
    before = before[:-len(declarations)]
    before += "".join(f"    double terminal{k};\n" for k in aliases)
    transfers = "".join(f"            terminal{k}=v{v};\n" for k, v in aliases.items())
    body = body.replace(assignments, transfers)
    _require(not re.search(r"\bpass\d+\b", before + body), "Escaping carry")

    names = {("pass" if k <= cert["end"] else "v") + str(k): f"terminal{k}"
             for k in aliases}
    # Reverse liveness over local definitions. Keep all checks, calls,
    # control flow and state stores. Reject any unfamiliar removable term.
    used, removed, kept = set(), [], []
    for line in reversed(tail.splitlines()):
        match = _DECL.fullmatch(line)
        if match:
            kind, name, rhs = match.groups()
            if name in names or name not in used:
                _require(kind == "double" and int(name[1:]) in allowed
                         and not re.search(r"[a-zA-Z_]\w*\s*\(|[/?:;]", rhs),
                         "Unexpected operation in removable terminal code")
                removed.append(name)
                continue
        line = _LOCAL.sub(lambda m: names.get(m[0], m[0]), line)
        used.update(_LOCAL.findall(line))
        kept.append(line)
    suffix = "\n".join(reversed(kept))
    _require(removed and not used.intersection(removed)
             and not re.search(r"\bpass\d+\b", suffix)
             and all(re.search(rf"\bterminal{k}\b", suffix) for k in aliases),
             "Incomplete terminal rewrite")
    result = before + start + body + end + suffix + "\n"
    # The substitutions must leave all explicit denominator checks intact.
    checks = lambda code: [s for s in code.splitlines() if "if (!isfinite(" in s]
    _require(checks(result) == checks(source), "Changed a finite/positive check")
    return result, removed


def terminal_kernel(simplified):
    """Return (C99 source, certificate), or raise ValueError for unsupported graphs.

    The compact loop's fixed-point guard, input checks, terminal thresholds,
    step and resistance ABI are retained. No sample-dependent identities are used.
    """
    source, cert = loop_kernel(simplified)
    aliases, allowed = _proof(simplified, cert)
    result, removed = _emit(source, cert, aliases, allowed)
    return result, dict(cert, terminal_source=len(result), terminal_voltages=aliases,
                        removed_terminal_locals=removed, original_carries=len(cert["carry"]),
                        terminal_carries=len(aliases))


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate model field")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export an optional terminal-voltage C99 kernel")
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        graph = json.loads(args.model.read_bytes(), object_pairs_hook=_unique)
        if not isinstance(graph, dict):
            raise ValueError("Expected a model object")
        _graph(graph)
        code, cert = terminal_kernel(simplify(graph))
        with args.output.open("x", encoding="ascii", newline="\n") as handle:
            handle.write(code)
        print(json.dumps(cert, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
