"""Role-independent sharing of negated operands at strict comparisons.

Treat -x and +0-x as interchangeable only inside ordered inequalities.  Both
signed zeros compare equal, and every comparison with NaN remains false. No
arithmetic value or signbit result is replaced by its opposite orientation.
"""
from portswitch_sr.export import _graph
from portswitch_sr.boolean_reuse import _metrics, _preflight, _Limit

_LEAF = {"literal", "input"}
_BOOL = {"gt", "pos", "neg", "not", "and", "or", "signbit"}


class _Pass:
    def __init__(self, model, spend):
        self.model = model
        self.nodes, self.outputs = _graph(model)
        self.spend = spend
        self.n = len(self.nodes)
        self.index = {node: i for i, node in enumerate(self.nodes)}
        self.zero = self.emit("literal", "0.0")
        self.boolean = []
        self.base = []
        self.wrappers = {}
        self.checks = []
        for i, (op, *args) in enumerate(self.nodes):
            if op == "inv":
                self.checks.append(i)
            if op == "literal":
                typed = args[0] in ("0.0", "1.0")
            elif op == "where":
                typed = self.boolean[args[1]] and self.boolean[args[2]]
            elif op == "abs" and self.nodes[args[0]][0] == "sub":
                # |P-Q| for P,Q in {+0,1} is an exact +0 or +1.
                typed = all(self.boolean[j] for j in self.nodes[args[0]][1:])
            else:
                typed = op in _BOOL
            self.boolean.append(typed)
            self.base.append((i, False))
            if op == "sub" and self.nodes[args[0]] in (("literal", "0.0"), ("literal", "-0.0")):
                self.wrap(i, args[1])
            if op == "mul":
                for j in (0, 1):
                    if self.nodes[args[j]] == ("literal", "-1.0"):
                        self.wrap(i, args[1 - j])
                        break

    def wrap(self, i, operand):
        x, sign = self.base[operand]
        self.base[i] = (x, not sign)
        if not sign:
            self.wrappers.setdefault(x, i)

    def emit(self, *node):
        if node not in self.index:
            self.spend(1)
            self.index[node] = len(self.nodes)
            self.nodes.append(node)
        return self.index[node]

    def orientations(self):
        # Each edge (-x,y) can use -x or -y. Choose the operand common to
        # the most uncovered comparisons first. A literal costs no operator.
        adj = {}
        for op, *a in self.nodes[:self.n]:
            if op != "gt":
                continue
            x, sx = self.base[a[0]]
            y, sy = self.base[a[1]]
            if sx != sy:
                adj.setdefault(x, set()).add(y)
                adj.setdefault(y, set()).add(x)
        rank = {}
        while adj:
            self.spend(len(adj))
            def key(x):
                return (self.nodes[x][0] == "literal", len(adj[x]),
                        x in self.wrappers, -x)
            best = max(adj, key=key)
            rank[best] = len(rank)
            for other in adj.pop(best):
                if other == best:
                    continue
                adj[other].remove(best)
                if not adj[other]:
                    del adj[other]
        return rank

    def rewrite(self, xor):
        rank = self.orientations()
        ids = []
        def minus(i):
            op, *a = self.nodes[i]
            if op == "literal":
                return self.emit("literal", repr(-float(a[0])))
            return self.emit("sub", self.zero, ids[i])

        for op, *args in self.nodes[:self.n]:
            self.spend(1)
            if op in _LEAF:
                j = self.emit(op, *args)
            elif op == "gt":
                x, sx = self.base[args[0]]
                y, sy = self.base[args[1]]
                if sx == sy:
                    left, right = (ids[y], ids[x]) if sx else (ids[x], ids[y])
                else:
                    if rank.get(y, self.n) < rank.get(x, self.n):
                        x, y = y, x
                    left, right = (minus(x), ids[y]) if sx else (ids[y], minus(x))
                j = self.emit("gt", left, right)
            elif op in ("neg", "pos"):
                x, sign = self.base[args[0]]
                if xor and self.boolean[x]:
                    j = ids[x] if (op == "pos") != sign else self.zero
                else:
                    j = self.emit("pos" if (op == "pos") != sign else "neg", ids[x])
            else:
                j = self.emit(op, *(ids[a] for a in args))
            ids.append(j)

        ordered = []
        seen = set()
        def visit(i):
            if i in seen:
                return
            seen.add(i)
            op, *args = self.nodes[i]
            if op not in _LEAF:
                for j in args:
                    visit(j)
            ordered.append(i)
        keep = [ids[i] for i in self.checks]
        roots = [ids[i] for i in self.outputs]
        for i in keep + roots:
            visit(i)
        # Preserve surviving order for compiled fixed-point blocks.
        live = seen
        ordered.clear()
        seen = set()
        for i in ids:
            if i in live:
                visit(i)
        bindings = []
        reserved = set(self.model["inputs"]) | set(self.model["channels"])
        env = {}
        for i in ordered:
            op, *a = self.nodes[i]
            if op == "literal":
                env[i] = float(a[0])
            elif op == "input":
                env[i] = self.model["inputs"][a[0]]
            else:
                name = "order_" + str(len(bindings))
                while name in reserved:
                    self.spend(len(name))
                    name += "x"
                env[i] = name
                reserved.add(name)
                bindings.append([name, [op, *(env[j] for j in a)]])
        return dict(self.model, format="portswitch-sr/2", bindings=bindings,
                    rules=[env[i] for i in roots])


def share_polarity(model, *, xor=True, max_work=300000):
    """Optimize strict comparisons on an already validated scalar DAG."""
    if type(xor) is not bool or type(max_work) is not int or not 0 <= max_work <= 300000:
        raise ValueError("Invalid pass options")

    def spend(n):
        nonlocal max_work
        max_work -= n
        if max_work < 0:
            raise _Limit

    try:
        _preflight(model, 4096, 192, spend)
        size, height = _metrics(model, 4096, 192)
        step = _Pass(model, spend)
        trial = step.rewrite(xor)
        after, depth = _metrics(trial, 4096, 192)
        if after >= size or depth > height:
            return model
        if step.checks:
            from portswitch_sr.compact import _kernel
            if _kernel(trial)[1]["repeated_nodes"] < _kernel(model)[1]["repeated_nodes"]:
                return model
        return trial
    except (_Limit, RecursionError):
        return model
