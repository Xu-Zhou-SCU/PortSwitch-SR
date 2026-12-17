"""Bounded local truth-table rewriting for a scalar PortSwitch-SR graph.

Only typed predicates enter the truth tables. Unexpanded leaves are assigned
independent truth values. An accepted identity therefore holds even if
the actual predicates are correlated. No measurements or labels are used.
"""
from functools import lru_cache
from itertools import combinations

from portswitch_sr.export import _graph
from portswitch_sr.boolean_reuse import _preflight, _metrics, _Limit


_BOOL = {"pos", "neg", "signbit", "gt", "and", "or", "not"}
_LOGIC = {"and", "or", "not", "where"}
_LEAF = {"input", "literal"}


@lru_cache(maxsize=10)
def _variables(n):
    # Bit k represents row k of the truth table, least significant input first.
    width = 1 << n
    full = (1 << width) - 1
    cols = [sum(1 << k for k in range(width) if (k >> i) & 1) for i in range(n)]
    return full, cols


class _Circuit:
    def __init__(self, model, spend, selectors, numeric, levels):
        self.model = model
        self.spend = spend
        self.selectors = selectors
        self.numeric = numeric
        self.levels = levels
        self.nodes = []
        self.index = {}
        self.typed = []
        self.support = []
        self.zero = self.emit("literal", "0.0")
        self.one = self.emit("literal", "1.0")

    def emit(self, *node):
        if node not in self.index:
            k = len(self.nodes)
            if k >= 8192:
                raise _Limit
            self.index[node] = k
            self.nodes.append(node)
            op, *args = node
            predicate = op in _BOOL or (op == "literal" and args[0] in ("0.0", "1.0"))
            if op == "where":
                predicate = self.typed[args[1]] and self.typed[args[2]]
            self.typed.append(predicate)
            mask = 0
            if op not in _LEAF:
                mask = 1 << k
                for a in args:
                    mask |= self.support[a]
            self.support.append(mask)
        return self.index[node]

    def table(self, roots, levels):
        expand = set()
        used = set(roots)
        layer = set(roots)
        for _ in range(levels):
            next_layer = set()
            for i in sorted(layer):
                op, *args = self.nodes[i]
                if op in _LOGIC | {"gt"} and all(self.typed[j] for j in args):
                    expand.add(i)
                    next_layer.update(args)
            self.spend(1 + len(layer))
            layer = next_layer - used
            used.update(next_layer)
            if not layer:
                break
        leaves = sorted(used - expand - {self.zero, self.one})
        if len(leaves) > 9 or len(used) > 24:
            return None
        full, columns = _variables(len(leaves))
        table = dict(zip(leaves, columns))
        table[self.zero] = 0
        table[self.one] = full
        for i in sorted(expand):
            op, *args = self.nodes[i]
            a, *b = [table[j] for j in args]
            if op == "not":
                val = full ^ a
            elif op == "and":
                val = a & b[0]
            elif op == "or":
                val = a | b[0]
            elif op == "gt":
                val = a & (full ^ b[0])
            else:
                val = (a & b[0]) | ((full ^ a) & b[1])
            table[i] = val
        return table, full

    def logic(self, root):
        op, *args = self.nodes[root]
        if not all(self.typed[j] for j in args):
            return root
        best = root
        cost = self.support[best].bit_count()
        for depth in range(2, self.levels + 1):
            context = self.table([root], depth)
            if context is None:
                break
            values, full = context
            target = values.pop(root)
            best_node = None
            self.spend(len(values)**2)
            for k, v in values.items():
                size = self.support[k].bit_count()
                if v == target and size < cost:
                    best, cost, best_node = k, size, None
                if (full ^ v) == target and size + 1 < cost:
                    cost, best_node = size + 1, ("not", k)
            for a, b in combinations(values, 2):
                x, y = values[a], values[b]
                if (x & y) == target:
                    binary = "and"
                elif (x | y) == target:
                    binary = "or"
                elif (x & (full ^ y)) == target:
                    # For values in {+0.0, 1.0}, x AND NOT y is x > y.
                    binary = "gt"
                elif (y & (full ^ x)) == target:
                    binary = "gt"
                    a, b = b, a
                else:
                    continue
                size = (self.support[a] | self.support[b]).bit_count() + 1
                if size < cost:
                    cost, best_node = size, (binary, a, b)
            if self.selectors:
                for a, x in values.items():
                    if x in (0, full):
                        continue
                    high = [i for i, v in values.items() if not ((v ^ target) & x)]
                    low = [i for i, v in values.items() if not ((v ^ target) & (full ^ x))]
                    self.spend(len(high)*len(low))
                    for b in high:
                        for c in low:
                            size = (self.support[a] | self.support[b] | self.support[c]).bit_count() + 1
                            if size < cost:
                                cost, best_node = size, ("where", a, b, c)
            if best_node is not None:
                best = self.emit(*best_node)
            if depth > len(values):
                break
        return best

    def state_product(self, a, b):
        # P*(1+Q) stays in {+0,1,2}. If Q implies P, P+Q is exact.
        for p, term in ((a, b), (b, a)):
            if not self.typed[p]:
                continue
            op, *args = self.nodes[term]
            if op != "add" or self.one not in args:
                continue
            q = args[1] if args[0] == self.one else args[0]
            if not self.typed[q]:
                continue
            for depth in range(self.levels + 1):
                context = self.table([p, q], depth)
                if context is None:
                    break
                values, full = context
                x, y = values[p], values[q]
                if not (x & y):
                    return p
                if not (y & (full ^ x)):
                    return self.emit("add", p, q)
                if not (x & (full ^ y)):
                    return self.emit("add", p, p)
        return self.emit("mul", a, b)

    def rewrite(self):
        nodes, roots = _graph(self.model)
        mapped = []
        inverse = []
        for op, *args in nodes:
            self.spend(1)
            if op in _LEAF:
                value = self.emit(op, *args)
            else:
                children = [mapped[i] for i in args]
                if self.numeric and op == "mul":
                    value = self.state_product(*children)
                elif op in _LOGIC:
                    if op == "where":
                        test, hi, lo = children
                        guard = self.nodes[test]
                        if guard[0] == "not" and self.typed[guard[1]]:
                            children = [guard[1], lo, hi]
                    value = self.logic(self.emit(op, *children))
                else:
                    value = self.emit(op, *children)
                if op == "inv":
                    inverse.append(value)
            mapped.append(value)
        outputs = [mapped[i] for i in roots]
        live = set(inverse + outputs)
        for i in range(len(self.nodes) - 1, -1, -1):
            if i in live and self.nodes[i][0] not in _LEAF:
                live.update(self.nodes[i][1:])
        env = {}
        reserved = set(self.model["inputs"]) | set(self.model["channels"])
        bindings = []
        for i, (op, *args) in enumerate(self.nodes):
            if i not in live:
                continue
            if op == "input":
                env[i] = self.model["inputs"][args[0]]
            elif op == "literal":
                env[i] = float(args[0])
            else:
                var = "cone_" + str(len(bindings))
                while var in reserved:
                    self.spend(len(var))
                    var += "x"
                reserved.add(var)
                bindings.append([var, [op, *(env[j] for j in args)]])
                env[i] = var
        return dict(self.model, format="portswitch-sr/2", bindings=bindings,
                    rules=[env[i] for i in outputs])


def reduce_cones(model, *, selectors=True, numeric=True, levels=4, max_work=3000000):
    """Reduce bounded Boolean cones while retaining every checked inverse.

    A default call may introduce where operators for Boolean functions.
    Set selectors=False to limit new logic to AND, OR, NOT and GT.
    A smaller graph is not necessarily a faster kernel. The native repeat
    guard is checked for graphs with inverses before accepting an alternative.
    """
    if type(levels) is not int or not 2 <= levels <= 5:
        raise ValueError("levels must be an integer from 2 to 5")
    if type(max_work) is not int or not 0 <= max_work <= 3000000:
        raise ValueError("Invalid work limit")
    if type(selectors) is not bool or type(numeric) is not bool:
        raise TypeError("Expected Boolean options")

    def spend(n):
        nonlocal max_work
        max_work -= n
        if max_work < 0:
            raise _Limit

    best = model
    try:
        _preflight(model, 4096, 192, spend)
        score, height = _metrics(model, 4096, 192)
        for _ in range(2):
            trial = _Circuit(best, spend, selectors, numeric, levels).rewrite()
            size, depth = _metrics(trial, 4096, 192)
            if size >= score or depth > height:
                break
            if any(n[0] == "inv" for n in _graph(best)[0]):
                from portswitch_sr.compact import _kernel
                current, new = (_kernel(m)[1] for m in (best, trial))
                if new["repeated_nodes"] < current["repeated_nodes"]:
                    break
            best, score, height = trial, size, depth
    except (_Limit, RecursionError):
        pass
    return best
