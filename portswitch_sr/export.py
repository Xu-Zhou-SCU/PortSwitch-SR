"""Export one validated expression DAG to independent scalar kernels.

Python step(x) returns the state codes. resistance(s, table) selects from
one row [Roff, Rdiode, Rigbt] per output. The C and Fortran implementations
share the ABI int step(const double *x, int *s) and
int resistance(const int *s, const double *table, double *r).
Pass contiguous arrays with the lengths and order shown in rules.csv.
A nonzero native return code means the result must be discarded.
"""
import csv
import math
import re
from pathlib import Path


_ARITY = {"signbit": 1, "inv": 1, "where": 3, "pos": 1, "neg": 1, "abs": 1, "not": 1,
          "gt": 2, "and": 2, "or": 2, "add": 2, "sub": 2, "mul": 2}
_ARITH = {"add": "+", "sub": "-", "mul": "*"}


def _graph(model):
    """Intern children before parents. Only numeric indexes enter source code."""
    inputs, channels, rules = (model[k] for k in ("inputs", "channels", "rules"))
    for names in (inputs, channels):
        if (not isinstance(names, (list, tuple)) or not names
                or not all(isinstance(s, str) and re.fullmatch("[A-Za-z][A-Za-z0-9_]*", s) for s in names)
                or len(set(names)) != len(names)):
            raise ValueError("Expected distinct alphanumeric names with optional underscores")
    if not isinstance(rules, (list, tuple)) or len(channels) != len(rules):
        raise ValueError("Supply one expression for each channel")
    positions = {name: i for i, name in enumerate(inputs)}
    ids, bindings = {}, {}

    def visit(e):
        if isinstance(e, str):
            if e in bindings:
                return bindings[e]
            if e not in positions:
                raise ValueError("Unknown variable")
            node = ("input", positions[e])
        elif isinstance(e, (int, float)) and math.isfinite(e):
            node = ("literal", repr(float(e)))
        elif (isinstance(e, (list, tuple)) and e and isinstance(e[0], str)
              and _ARITY.get(e[0]) == len(e)-1):
            node = (e[0], *(visit(child) for child in e[1:]))
        else:
            raise ValueError("Unknown operator, wrong arity or invalid constant")
        return ids.setdefault(node, len(ids))

    if 'bindings' in model:
        if model.get('format') != 'portswitch-sr/2' or not isinstance(model['bindings'], (list, tuple)):
            raise ValueError("Shared expressions require format portswitch-sr/2")
        for item in model['bindings']:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Expected binding pairs")
            key, expr = item
            if (not isinstance(key, str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]*', key)
                    or key in positions or key in bindings or key in channels):
                raise ValueError("Invalid or repeated binding")
            bindings[key] = visit(expr)
    outputs = [visit(e) for e in rules]
    return list(ids), outputs


def _expr(node, lang):
    op, *args = node
    f = lang == "f90"
    if op == "input":
        return f"x({args[0]+1})" if f else f"x[{args[0]}]"
    if op == "literal":
        return args[0] + ("_c_double" if f else "")
    refs = [f"t({j+1})" if f else f"t[{j}]" for j in args]
    a, b = refs[0], refs[-1]
    if op == "signbit":
        if f:
            return f"merge(1.0_c_double, 0.0_c_double, ieee_is_negative({a}))"
        if lang == "py":
            return f"float(math.copysign(1.0, {a}) < 0.0)"
        return f"signbit({a}) ? 1.0 : 0.0"
    if op == "inv":
        return ("1.0_c_double" if f else "1.0") + " / " + a
    if op == "where":
        if f:
            return f"merge({refs[1]}, {b}, {a} > 0.5_c_double)"
        return f"({refs[1]} if {a} > 0.5 else {b})" if lang == "py" else f"({a} > 0.5 ? {refs[1]} : {b})"
    if op in _ARITH:
        return f"{a} {_ARITH[op]} {b}"
    if op == "abs":
        return f"fabs({a})" if lang == "c" else f"abs({a})"
    if op in ("and", "or"):
        operators = {"and": "&&", "or": "||"}
        join = operators[op] if lang == "c" else f".{op}." if f else op
        cond = f"({a} > 0.5) {join} ({b} > 0.5)"
    else:
        cond = {"pos": f"{a} > 0.0", "neg": f"{a} < 0.0",
                "not": f"{a} <= 0.5", "gt": f"{a} > {b}"}[op]
    if f:
        return f"merge(1.0_c_double, 0.0_c_double, {cond})"
    return f"float({cond})" if lang == "py" else f"({cond}) ? 1.0 : 0.0"


def _assignments(nodes, lang):
    for k, node in enumerate(nodes):
        if node[0] == "inv":
            j = node[1]
            if lang == "py":
                yield f"    if not math.isfinite(t[{j}]) or t[{j}] <= 0:"
                yield '        raise ValueError("Expected a finite positive denominator")'
            elif lang == "c":
                yield f"    if (!isfinite(t[{j}]) || t[{j}] <= 0.) return 1;"
            else:
                yield f"    if (.not. ieee_is_finite(t({j+1})) .or. t({j+1}) <= 0.0_c_double) return"
        expression = _expr(node, lang)
        if lang == "f90":
            yield f"    t({k+1}) = {expression}"
        else:
            yield f"    t[{k}] = {expression}" + (";" if lang == "c" else "")


def _python(n, nodes, outputs):
    lines = ["import math", "", "", "def step(x):", "    x = tuple(map(float, x))",
             f"    if len(x) != {n} or not all(map(math.isfinite, x)):",
             '        raise ValueError("Check input count and finite values")',
             f"    t = [0.0] * {len(nodes)}"]
    lines.extend(_assignments(nodes, "py"))
    lines += ["    s = [" + ", ".join(f"t[{k}]" for k in outputs) + "]",
              "    if not all(v in (0, 1, 2) for v in s):",
              '        raise ValueError("Invalid output state")',
              "    return list(map(int, s))", "", "",
              "def resistance(s, table):",
              f"    if len(s) != {len(outputs)} or len(s) != len(table):",
              '        raise ValueError("Expected a state and a resistance row per channel")',
              "    r = []", "    for v, row in zip(s, table):",
              "        if v not in (0, 1, 2) or len(row) != 3:",
              '            raise ValueError("Invalid state or resistance row")',
              "        value = float(row[int(v)])",
              "        if not math.isfinite(value) or value < 0:",
              '            raise ValueError("Invalid resistance")',
              "        r.append(value)", "    return r", ""]
    return "\n".join(lines)


def _c(n, nodes, outputs):
    lines = ["#include <math.h>", "#ifdef __cplusplus", 'extern "C" {', "#endif", "",
             f"/* {n} input values and {len(outputs)} states in rules.csv order. */",
             "int step(const double *x, int *s) {",
             "    if (!x || !s) return 1;",
             f"    for (int i = 0; i < {n}; ++i) if (!isfinite(x[i])) return 1;",
             f"    double t[{len(nodes)}];"]
    lines.extend(_assignments(nodes, "c"))
    for j, k in enumerate(outputs):
        lines += [f"    if (t[{k}] != 0 && t[{k}] != 1 && t[{k}] != 2) return 1;",
                  f"    s[{j}] = (int)t[{k}];"]
    return "\n".join(lines + _c_end(len(outputs)))


def _c_end(count):
    return ["    return 0;", "}", "",
              "int resistance(const int *s, const double *table, double *r) {",
              "    if (!s || !table || !r) return 1;",
              f"    for (int j = 0; j < {count}; ++j) {{",
              "        if (s[j] < 0 || s[j] > 2) return 1;",
              "        r[j] = table[3*j + s[j]];",
              "        if (!isfinite(r[j]) || r[j] < 0) return 1;",
              "    }", "    return 0;", "}", "#ifdef __cplusplus", "}", "#endif", ""]


def _fortran(n, nodes, outputs):
    m = len(outputs)
    imports = "ieee_is_finite"
    if any(node[0] == "signbit" for node in nodes):
        imports += ", ieee_is_negative"
    lines = ["module portswitch_model", "  use iso_c_binding",
             "  use ieee_arithmetic, only: " + imports, "  implicit none", "contains",
             '  integer(c_int) function step(x,s) bind(C,name="step")',
             f"    real(c_double), intent(in) :: x({n})",
             f"    integer(c_int), intent(out) :: s({m})",
             f"    real(c_double) :: t({len(nodes)})",
             "    step = 1", "    if (.not. all(ieee_is_finite(x))) return"]
    lines.extend(_assignments(nodes, "f90"))
    for j, k in enumerate(outputs):
        lines += [f"    if (all(t({k+1}) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return",
                  f"    s({j+1}) = int(t({k+1}), c_int)"]
    lines += ["    step = 0", "  end function step", "",
              '  integer(c_int) function resistance(s,table,r) bind(C,name="resistance")',
              f"    integer(c_int), intent(in) :: s({m})",
              f"    real(c_double), intent(in) :: table(3,{m})",
              f"    real(c_double), intent(out) :: r({m})", "    integer :: j",
              "    resistance = 1", f"    do j = 1, {m}",
              "      if (s(j) < 0 .or. s(j) > 2) return", "      r(j) = table(s(j)+1,j)",
              "      if (.not. ieee_is_finite(r(j)) .or. r(j) < 0) return", "    end do",
              "    resistance = 0", "  end function resistance", "end module portswitch_model", ""]
    return "\n".join(lines)


def _symbolic(model, nodes, outputs):
    """Expressions use one-based indices in print. Executable arrays follow each language."""
    def label(name):
        return r"\mathtt{" + name.replace("_", r"\_") + "}"

    def t(k):
        return "t_{" + str(k+1) + "}"

    for j, name in enumerate(model["inputs"], 1):
        yield "input", f"x{j}", name, f"x_{{{j}}} = {label(name)}"
    for k, (op, *args) in enumerate(nodes):
        if op == "input":
            plain = f"x{args[0]+1}"
            tex = f"x_{{{args[0]+1}}}"
        elif op == "literal":
            plain = args[0]
            tex = re.sub(r"e([+-]?\d+)", r"\\times 10^{\1}", plain)
        else:
            plain = op + "(" + ", ".join(f"t{i+1}" for i in args) + ")"
            a, b = t(args[0]), t(args[-1])
            if op == "abs":
                tex = f"|{a}|"
            elif op == "signbit":
                tex = r"\operatorname{signbit}(" + a + ")"
            elif op == "inv":
                tex = "1/" + a
            elif op == "where":
                tex = r"\operatorname{if}(" + a + ">0.5," + t(args[1]) + "," + b + ")"
            elif op in _ARITH:
                tex = a + ("\\cdot " if op == "mul" else _ARITH[op]) + b
            else:
                test = {"pos": f"{a}>0", "neg": f"{a}<0", "gt": f"{a}>{b}",
                        "not": a + r"\leq 0.5", "and": f"({a}>0.5)\\wedge({b}>0.5)",
                        "or": f"({a}>0.5)\\vee({b}>0.5)"}[op]
                tex = r"\mathbf{1}[" + test + "]"
        yield "node", f"t{k+1}", plain, t(k) + " = " + tex
    for channel, k in zip(model["channels"], outputs):
        yield "output", channel, f"t{k+1}", label(channel) + " = " + t(k)


def export(model: dict, directory: Path, *, c_source=None):
    """Generate five self-contained files in a new or empty directory."""
    nodes, outputs = _graph(model)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    writers = {"model.py": _python, "model.c": _c, "model.f90": _fortran}
    for name in [*writers, "rules.csv", "rules.tex"]:
        if (directory / name).exists():
            raise FileExistsError(directory / name)
    for name, generate in writers.items():
        with (directory / name).open("x", encoding="ascii") as stream:
            stream.write(c_source if name == "model.c" and c_source is not None
                         else generate(len(model["inputs"]), nodes, outputs))
    with (directory / "rules.csv").open("x", newline="", encoding="ascii") as f, \
            (directory / "rules.tex").open("x", encoding="ascii") as tex:
        writer = csv.writer(f)
        writer.writerow(("kind", "symbol", "expression"))
        for kind, symbol, expr, math_text in _symbolic(model, nodes, outputs):
            writer.writerow((kind, symbol, expr))
            tex.write("\\noindent\\(" + math_text + "\\)\\par\n")
    return directory
