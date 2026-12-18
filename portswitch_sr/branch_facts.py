"""Use facts known on an observable Boolean branch to restrict its private cone."""
from collections import Counter, defaultdict
from functools import lru_cache

from portswitch_sr.export import _graph
from portswitch_sr.boolean_reuse import _metrics, _preflight, _Limit

_LEAF = {"input", "literal"}
_TYPED = {"and", "or", "not", "neg", "pos", "signbit", "gt"}


class _Facts:
    def __init__(self, model, spend):
        self.model = model
        self.spend = spend
        self.nodes, self.roots = _graph(model)
        self.needs = Counter(self.roots)
        self.boolean = []
        self.checks = []
        # Keys are exact Boolean facts (node, truth). Consequences may be
        # inverted only by contraposition, never by changing < to >=.
        self.imp = defaultdict(list)
        thresholds = defaultdict(list)
        index = {node: i for i, node in enumerate(self.nodes)}
        for i, (op, *args) in enumerate(self.nodes):
            if op not in _LEAF:
                self.needs.update(args)
            if op == "inv":
                self.checks.append(i)
            boo = op in _TYPED or (op == "literal" and args[0] in ("0.0", "1.0"))
            if op == "where":
                boo = self.boolean[args[1]] and self.boolean[args[2]]
            self.boolean.append(boo)
            if op in ("and", "or", "gt", "not") and all(self.boolean[j] for j in args):
                if op == "not":
                    for flag in (True, False):
                        self.imp[i, flag].append((args[0], not flag))
                elif op in ("and", "or"):
                    flag = op == "and"
                    self.imp[i, flag].extend((j, flag) for j in args)
                else:
                    self.imp[i, True].extend(((args[0], True), (args[1], False)))
            if op in ("pos", "neg"):
                thresholds[args[0]].append((i, op == "pos", 0.))
            if op == "gt":
                a, b = args
                if ("gt", b, a) in index:
                    self.imp[i, True].append((index["gt", b, a], False))
                for j in (0, 1):
                    constant = self.nodes[args[1-j]]
                    if constant[0] == "literal":
                        thresholds[args[j]].append((i, j == 0, float(constant[1])))
        # A nonzero strict bound implies both a known sign bit and nonzero
        # magnitude. Equality at zero, including -0.0, implies neither here.
        for base, rules in thresholds.items():
            spend(3 * len(rules)**2)
            for i, above, t in rules:
                if (above and t >= 0) or (not above and t <= 0):
                    if ("signbit", base) in index:
                        self.imp[i, True].append((index["signbit", base], not above))
                    if ("pos", index.get(("abs", base))) in index:
                        self.imp[i, True].append((index["pos", index["abs", base]], True))
                for j, other, v in rules:
                    if i == j:
                        continue
                    if above == other:
                        if (t >= v if above else t <= v):
                            self.imp[i, True].append((j, True))
                            self.imp[j, False].append((i, False))
                    elif (t >= v if above else t <= v):
                        self.imp[i, True].append((j, False))
        # A predicate in each pair must be exactly 0 or 1 for contraposition.
        for (i,v), facts in list(self.imp.items()):
            for j,t in list(facts):
                self.imp[j, not t].append((i, not v))

    def extend(self, context, i, flag):
        """Close a conjunction of assumptions under the one-way implications."""
        if not self.boolean[i]:
            return context
        bits = list(context)
        work = [(i, flag)]
        while work:
            j, t = work.pop()
            if bits[t] & (1 << j):
                continue
            bits[t] |= 1 << j
            self.spend(1 + len(self.imp.get((j,t), ())))
            work.extend(self.imp.get((j, t), ()))
        return tuple(bits)

    def rewrite(self, direction):
        """Pick one witness per binary operation, then specialize its sibling.

        A conjunction only needs its other operand when the witness holds.
        A disjunction needs it when the witness is false. For a comparison
        P > Q of Booleans, P matters only when Q is false and conversely.
        Shared subgraphs remain unconditional, except that a known root can
        be replaced locally. Every inverse is evaluated unconditionally.
        """
        ops = []
        lookup = {}
        def intern(*node):
            if node not in lookup:
                lookup[node] = len(ops)
                ops.append(node)
            return lookup[node]
        zero = intern("literal", "0.0")
        one = intern("literal", "1.0")
        empty = (0, 0)
        @lru_cache(None)
        def visit(i, ctx):
            self.spend(1)
            if ctx[0] & (1 << i):
                return zero
            if ctx[1] & (1 << i):
                return one
            op, *args = self.nodes[i]
            if op in _LEAF:
                return intern(op,*args)
            if ctx != empty and (self.needs[i] > 1 or op == "inv"):
                return visit(i, empty)
            if op == "where" and self.boolean[args[0]]:
                c, t, f = args
                d = visit(c,ctx)
                high = visit(t, self.extend(ctx,c,True))
                low = visit(f, self.extend(ctx,c,False))
                if d == one or high == low:
                    return high
                if d == zero:
                    return low
                return intern(op,d,high,low)
            if op == "not" and self.boolean[args[0]]:
                u = visit(args[0],ctx)
                return one if u==zero else zero if u==one else intern(op,u)
            if op in ("and","or","gt") and all(self.boolean[k] for k in args):
                a,b=args
                rev = (direction == 1 or (direction == 2 and b < a)
                       or (direction == 3 and b > a))
                # Restrict just one side using an unmodified witness.
                if rev:
                    v = visit(b,ctx)
                    u = visit(a,self.extend(ctx,b,op=="and"))
                else:
                    u = visit(a,ctx)
                    v = visit(b,self.extend(ctx,a,op!="or"))
                if op=="and":
                    if zero in (u,v):return zero
                    if u==one:return v
                    if v==one or u==v:return u
                elif op=="or":
                    if one in (u,v):return one
                    if u==zero:return v
                    if v==zero or u==v:return u
                else:
                    if u==zero or v==one or u==v:return zero
                    if v==zero:return u
                    if u==one:return intern("not",v)
                return intern(op,u,v)
            return intern(op,*(visit(j,ctx) for j in args))

        guards=[visit(i,empty) for i in self.checks]
        roots=[visit(i,empty) for i in self.roots]
        visit.cache_clear()
        live=set(guards+roots)
        for i in range(len(ops)-1,-1,-1):
            if i in live and ops[i][0] not in _LEAF:
                live.update(ops[i][1:])
        env={}
        bindings=[]
        reserved=set(self.model["inputs"])|set(self.model["channels"])
        for i,(op,*args) in enumerate(ops):
            if i not in live:continue
            if op=="input":env[i]=self.model["inputs"][args[0]]
            elif op=="literal":env[i]=float(args[0])
            else:
                name="branch_"+str(len(bindings))
                while name in reserved:
                    self.spend(len(name))
                    name+="x"
                env[i]=name
                reserved.add(name)
                bindings.append([name,[op,*(env[j] for j in args)]])
        return dict(self.model,format="portswitch-sr/2",bindings=bindings,rules=[env[i] for i in roots])


def restrict_branches(model, *, max_work=1000000):
    """Preserve all inverse guards; return the input unchanged on resource limits."""
    if type(max_work) is not int or not 0 <= max_work <= 1000000:
        raise ValueError("Invalid work cap")
    def spend(n):
        nonlocal max_work
        max_work -= n
        if max_work < 0:
            raise _Limit
    best=model
    try:
        _preflight(model,4096,192,spend)
        rank,height=_metrics(model,4096,192)
        for _ in range(2):
            old=rank
            graph=_Facts(best,spend)
            for direction in range(4):
                trial=graph.rewrite(direction)
                size,depth=_metrics(trial,4096,192)
                if size>=rank or depth>height:continue
                if graph.checks:
                    from portswitch_sr.compact import _kernel
                    if _kernel(trial)[1]["repeated_nodes"]<_kernel(best)[1]["repeated_nodes"]:
                        continue
                best,rank,height=trial,size,depth
            if old==rank:break
    except (_Limit,RecursionError):
        pass
    return best
