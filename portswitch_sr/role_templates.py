"""Exact structural templates under a finite group of signed channel maps.

This audit never fits, executes, or edits a model. It counts different input
roles of the same formula, not reusable numerical values. Every lookup uses
full tuple equality. Device-oriented measurements keep their sign. A declared
port reversal flips the sign of that input at every history lag.
"""
from collections import Counter, defaultdict
import re

from portswitch_sr.export import _graph


_PRED = frozenset(("and", "or", "gt", "pos", "neg", "signbit", "not"))
_DEVICE = re.compile(r"(G|vce|ice|s)([1-9][0-9]*)")
_HISTORY = re.compile(r"(.+?)(_prev[0-9]*)?")


def _role(names, channels, spec):
    """A source position reads the indicated old position (one based)."""
    order = tuple(spec["channels"])
    if (any(type(i) is not int for i in order)
            or sorted(order) != list(range(1, channels + 1))):
        raise ValueError("Expected a one-based channel permutation")
    if "negate" in spec and "reverse" in spec:
        raise ValueError("Use one signed-port convention")
    reverse = spec.get("reverse", spec.get("negate", ()))
    if not isinstance(reverse, (tuple, list)) or len(set(reverse)) != len(reverse):
        raise ValueError("Expected distinct reversed port names")
    ports = spec.get("ports", {})
    positions = {name: j + 1 for j, name in enumerate(names)}
    base_names = [_HISTORY.fullmatch(x).groups() for x in names]
    external = {stem for stem, _ in base_names if not _DEVICE.fullmatch(stem)}
    if (not isinstance(ports, dict) or not set(ports) <= external
            or not set(ports.values()) <= external or not set(reverse) <= external):
        raise ValueError("Expected external ports present in the input schema")
    inputs = []
    for stem, suffix in base_names:
        device = _DEVICE.fullmatch(stem)
        if device:
            j = int(device[2])
            if j > channels:
                raise ValueError("Device outside channel order")
            dest = device[1] + str(order[j - 1])
        else:
            dest = ports.get(stem, stem)
        pos = positions.get(dest + (suffix or ""))
        if pos is None:
            raise ValueError("Role must preserve all histories")
        inputs.append(-pos if stem in reverse else pos)
    if len(set(map(abs, inputs))) != len(inputs):
        raise ValueError("Input map is not bijective")
    return order, tuple(inputs)


def _group(names, count, roles):
    if not isinstance(roles, (tuple, list)) or not 1 <= len(roles) <= 64:
        raise ValueError("Supply one to 64 role maps")
    group = [_role(names, count, r) for r in roles]
    unique = set(group)
    if len(unique) != len(group):
        raise ValueError("Duplicate role")
    identity = (tuple(range(1, count + 1)), tuple(range(1, len(names) + 1)))
    if identity not in unique:
        raise ValueError("Include the identity role")
    for o1, m1 in group:
        for o2, m2 in group:
            composed = (tuple(o2[i - 1] for i in o1),
                        tuple(m2[abs(i) - 1] * (1 if i > 0 else -1) for i in m1))
            if composed not in unique:
                raise ValueError("Role set must be closed under composition")
    return group, group.index(identity)


def _bounded(model):
    if max(len(model["inputs"]), len(model["channels"]),
           len(model.get("bindings", ())), len(model["rules"])) > 4096:
        raise ValueError("Role audit schema limit exceeded")
    # Bound the uninterned walk too, including Python lists with shared tails.
    remaining = 100000
    for part in (model["rules"], (b[1] for b in model.get("bindings", ()))):
        for expr in part:
            stack = [(expr, 0)]
            while stack:
                x, depth = stack.pop()
                remaining -= 1
                if remaining < 0 or depth > 128:
                    raise ValueError("Role audit expression limit exceeded")
                if isinstance(x, (tuple, list)):
                    if len(x) > 4:
                        raise ValueError("Invalid operator arity")
                    stack.extend((arg, depth + 1) for arg in x[1:])
    nodes, roots = _graph(model)
    if len(nodes) > 4096:
        raise ValueError("Role audit graph limit exceeded")
    return nodes, roots


def role_templates(model, roles, *, commute=False, polarity=False):
    """Return exact structural orbits and their witnesses, without samples.

    The roles must form a closed group including identity. 'channels' is the
    one-based source order, 'ports' is a port-name map, and 'reverse' (also
    accepted as 'negate') gives source port names that change sign. An optional
    signed terminal is encoded exactly as mul(-1.0, port). The sign adapter
    itself remains a separate, counted operation. neg(x) is the predicate x<0.
    Only AND and OR may swap their two operands when commute=True. If
    polarity=True, abs(-x)=abs(x), pos(-x)=neg(x), (-x)>(-y) iff y>x
    and (-x)-(-y)=y-x are also used on finite raw terminals only. No
    reassociation, threshold fitting, or modal reorientation occurs.

    Node IDs index export._graph(model)[0]. The template count includes every
    operator in the exported graph, including checked inverses and bindings.
    Distinct role instances still require their own runtime evaluation.
    """
    if not isinstance(commute, bool) or not isinstance(polarity, bool):
        raise TypeError("Options must be Boolean")
    nodes, roots = _bounded(model)
    group, identity = _group(model["inputs"], len(roots), roles)
    signed = {j for _, m in group for j, v in enumerate(m) if v < 0}
    wrappers = {i: nodes[n[2]][1] for i, n in enumerate(nodes)
                if n[0] == "mul" and nodes[n[1]] == ("literal", "-1.0")
                and nodes[n[2]][0] == "input" and nodes[n[2]][1] in signed}
    raw = {i: n[1] + 1 for i, n in enumerate(nodes) if n[0] == "input"}
    raw.update({i: -j - 1 for i, j in wrappers.items()})
    pool = {}

    def polar_key(op, args, mapping):
        # Do not move minus signs through arithmetic. Only raw, finite port
        # values and their explicit sign adapters enter these identities.
        values = [mapping[abs(x) - 1] * (1 if x > 0 else -1)
                  for x in (raw[j] for j in args)]
        first = values[0]
        if op == "abs":
            return ("magnitude", abs(first))
        if op in ("pos", "neg"):
            return ("direction", first if op == "pos" else -first)
        pair = min((first, values[1]), (-values[1], -first))
        return ("signed_pair", op, pair)

    def signature(mapping):
        ids = []
        for i, (op, *args) in enumerate(nodes):
            if op == "input":
                key = ("input", mapping[args[0]])
            elif op == "literal":
                key = ("literal", args[0])  # repr(float), including negative zero
            elif i in wrappers:
                key = ("input", -mapping[wrappers[i]])
            elif (polarity and op in ("abs", "pos", "neg", "gt", "sub")
                  and all(j in raw for j in args)):
                key = polar_key(op, args, mapping)
            else:
                children = [ids[j] for j in args]
                if commute and op in ("and", "or"):
                    children.sort()
                key = (op, *children)
            ids.append(pool.setdefault(key, len(pool)))
        return ids
    images = [signature(m) for _, m in group]
    base = images[identity]
    ops = [i for i, n in enumerate(nodes) if n[0] not in ("input", "literal")]
    atoms = [i for i in ops if i not in wrappers]
    # Closure guarantees identical minimum signatures iff two rooted ordered
    # expressions are related by a member of the supplied finite group.
    orbits = defaultdict(dict)
    for i in atoms:
        key = min(image[i] for image in images)
        orbits[key].setdefault(base[i], i)
    category = Counter()
    families = []
    for distinct in orbits.values():
        if len(distinct) < 2:
            continue
        src = next(iter(distinct.values()))
        variants = []
        for code, j in distinct.items():
            if j == src:
                continue
            role = next(k for k, img in enumerate(images) if img[src] == code)
            variants.append({"node": j, "role": role})
        op = nodes[src][0]
        kind = "predicate" if op in _PRED else "selector" if op == "where" else "arithmetic"
        category[kind] += len(variants)
        families.append({"node": src, "op": op, "variants": variants})
    whole = []
    for k, (order, _) in enumerate(group):
        for j, dest in enumerate(order):
            if j + 1 != dest and images[k][roots[j]] == base[roots[dest - 1]]:
                whole.append({"source": j + 1, "target": dest, "role": k})
    references = sum(category.values())
    duplicate = len(atoms) - len(set(base[i] for i in atoms))
    return dict(operators=len(ops), signed_adapters=len(wrappers),
                template_count=len(ops) - references - duplicate,
                role_references=references, same_role_duplicates=duplicate,
                categories=dict(category), whole=whole, families=families)
