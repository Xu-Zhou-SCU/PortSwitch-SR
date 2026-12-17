"""Bounded exact Boolean factoring on an already simplified scalar DAG.

This pass treats numeric expressions as opaque, ordered atoms. It never
reassociates arithmetic, substitutes a voltage/current sign, or infers a
relation from samples. Boolean literals use the exporter's representation,
where the value -0.0 is distinct from the Boolean literal +0.0.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations

from portswitch_sr.export import _graph

BINARY = {"and": "or", "or": "and"}
BOOL = {"and", "or", "not", "gt", "pos", "neg", "signbit"}
LEAF = {"input", "literal"}


class _Limit(Exception):
    """The optional optimization ran out of resources."""


def _preflight(model, max_nodes, max_depth, spend):
    # Bound the uninterned expression walk as well as the deduplicated DAG.
    bindings = model.get("bindings", ())
    rules = model["rules"]
    if max(len(model["inputs"]), len(rules), len(bindings)) > max_nodes:
        raise _Limit
    available = 65536
    for expressions in (rules, (pair[1] for pair in bindings)):
        for expr in expressions:
            stack = [(expr, 0)]
            while stack:
                obj, depth = stack.pop()
                spend(1)
                available -= 1
                if depth > max_depth or available < 0:
                    raise _Limit
                if isinstance(obj, (tuple, list)):
                    if len(obj) > 4:
                        raise ValueError("Too many operands")
                    stack.extend((q, depth + 1) for q in obj[1:])


def _metrics(model, max_nodes, max_depth):
    nodes, outputs = _graph(model)
    if len(nodes) > max_nodes:
        raise _Limit
    depth = []
    count = 0
    for op, *args in nodes:
        if op in LEAF:
            depth.append(0)
        else:
            count += 1
            depth.append(1 + max(depth[j] for j in args))
            if depth[-1] > max_depth:
                raise _Limit
    return count, max(depth, default=0)


class _Pass:

    def __init__(self, model, spend, flatten=False):
        self.spend = spend
        self.model = model
        self.n, self.roots = _graph(model)
        self.idx = {n: i for i, n in enumerate(self.n)}
        self.keep = [i for i, n in enumerate(self.n) if n[0] == 'inv']
        self.allow = flatten
        self.pos = self.intern('literal', '1.0')
        self.zero = self.intern('literal', '0.0')
        self.terms = lru_cache(None)(self._terms)
        self.size = lru_cache(None)(self._size)
        self.improve = lru_cache(None)(self._improve)

    def intern(self, *node):
        self.spend(1)
        if node not in self.idx:
            if len(self.n) >= 16384:
                raise _Limit
            self.idx[node] = len(self.n)
            self.n.append(node)
        return self.idx[node]

    def boolean(self, i):
        """Only predicate results and exact +0/+1 literals are known Boolean."""
        return self.n[i][0] in BOOL or i == self.pos or i == self.zero

    def negate(self, i):
        assert self.boolean(i)
        if i == self.pos:
            return self.zero
        if i == self.zero:
            return self.pos
        op, x, *_ = self.n[i]
        if op == 'not' and self.boolean(x):
            return x
        return self.intern('not', i)

    def _size(self, i):
        if self.n[i][0] in LEAF:
            return frozenset()
        self.spend(1 + sum((len(self.size(j)) for j in self.n[i][1:])))
        return frozenset([i]).union(*(self.size(j) for j in self.n[i][1:]))

    def _terms(self, op, i):
        if self.n[i][0] != op or not all((self.boolean(j) for j in self.n[i][1:])):
            return frozenset((i,))
        self.spend(1 + sum((len(self.terms(op, j)) for j in self.n[i][1:])))
        return self.terms(op, self.n[i][1]) | self.terms(op, self.n[i][2])

    def literal(self, i):
        op, *args = self.n[i]
        if op == 'not' and self.boolean(args[0]):
            return (args[0], False)
        return (i, True)

    def exclusive(self, i, j):
        """Strict comparisons exclude each other. Neither need hold at a tie or NaN."""
        a, b = (self.n[i], self.n[j])
        if a[0] == b[0] == 'gt' and a[1:] == b[:0:-1]:
            return True
        if {a[0], b[0]} == {'pos', 'neg'} and a[1] == b[1]:
            return True
        return False

    def basic(self, op, i, j):
        assert self.boolean(i) and self.boolean(j)
        if i == j:
            return i
        empty, full = (self.pos, self.zero) if op == 'and' else (self.zero, self.pos)
        if i == empty:
            return j
        if j == empty:
            return i
        if full in (i, j):
            return full
        a, ai = self.literal(i)
        b, bj = self.literal(j)
        if a == b and ai != bj:
            return full
        if self.exclusive(a, b):
            if ai == bj == (op == 'and'):
                return full
            if ai != bj:
                return i if ai == (op == 'and') else j
        return self.intern(op, min(i, j), max(i, j))

    def fold(self, op, terms):
        value = self.pos if op == 'and' else self.zero
        for i in sorted(terms):
            value = self.basic(op, value, i)
        return value

    def _improve(self, op, a, b, d):
        """Factor common Boolean contexts and try De Morgan on typed operands only."""
        self.spend(4)
        original = self.basic(op, a, b)
        if original in (a, b, self.pos, self.zero) or not d:
            return original
        options = [original]
        i, j = (self.n[a], self.n[b])
        if i[0] == j[0] == 'not' and self.boolean(i[1]) and self.boolean(j[1]):
            options.append(self.negate(self.improve(BINARY[op], i[1], j[1], d - 1)))
        for inner in BINARY:
            left, right = (self.terms(inner, a), self.terms(inner, b))
            both = left & right
            if both:
                x = self.fold(inner, left - both)
                y = self.fold(inner, right - both)
                rem = self.improve(op, x, y, d - 1)
                options.append(self.basic(inner, self.fold(inner, both), rem))
        if self.allow and d > 1:
            terms = self.terms(op, original)
            if 3 <= len(terms) <= 12:
                for i, j in combinations(sorted(terms), 2):
                    trial = self.improve(op, i, j, d - 1)
                    if len(self.size(trial)) < len(self.size(self.basic(op, i, j))):
                        options.append(self.basic(op, trial, self.fold(op, terms - {i, j})))
        return min(options, key=lambda k: len(self.size(k)))

    def serialize(self, roots, checks, schedule):
        """Keep checked inverse anchors in graph order even if no output needs them."""
        bindings = []
        env = {}
        reserved = set(self.model['inputs']) | set(self.model['channels'])

        def visit(k):
            if k in env:
                return env[k]
            op, *args = self.n[k]
            if op == 'literal':
                r = float(args[0])
            elif op == 'input':
                r = self.model['inputs'][args[0]]
            else:
                expr = [op, *map(visit, args)]
                r = 'factor_' + str(len(bindings))
                while r in reserved:
                    self.spend(len(r))
                    r += 'x'
                bindings.append([r, expr])
                reserved.add(r)
            env[k] = r
            return r
        # Preserve the original order of surviving operations, including
        # repeated blocks suitable for guarded native fast paths.
        live = set(roots + checks)
        queue = list(live)
        while queue:
            i = queue.pop()
            if self.n[i][0] not in LEAF:
                for j in self.n[i][1:]:
                    if j not in live:
                        live.add(j)
                        queue.append(j)
        if checks:
            for i in schedule:
                if i in live:
                    visit(i)
        for i in checks:
            visit(i)
        out = dict(self.model)
        out['format'] = 'portswitch-sr/2'
        out['rules'] = list(map(visit, roots))
        out['bindings'] = bindings
        return out

    def round(self, depth=8):
        """Keep raw numeric NOT, threshold comparisons and arithmetic ordered."""
        ids = []
        old_count = max(self.roots + self.keep) + 1
        for i, (op, *args) in enumerate(self.n[:old_count]):
            if op in LEAF:
                ids.append(i)
                continue
            a = [ids[j] for j in args]
            if op in BINARY and all(map(self.boolean, a)):
                v = self.improve(op, *a, depth)
            elif op == 'not' and self.boolean(a[0]):
                v = self.negate(a[0])
            else:
                v = self.intern(op, *a)
            ids.append(v)
        return self.serialize([ids[i] for i in self.roots], [ids[i] for i in self.keep], ids)

    def share(self):
        """Flatten single-consumer Boolean chains and extract frequent operand pairs."""
        n0 = max(self.roots + self.keep) + 1
        consumers = Counter(self.roots + self.keep)
        for op, *a in self.n[:n0]:
            if op not in LEAF:
                consumers.update(a)

        def gather(op, j):
            self.spend(1)
            if consumers[j] == 1 and self.n[j][0] == op and all((self.boolean(x) for x in self.n[j][1:])):
                return gather(op, self.n[j][1]) | gather(op, self.n[j][2])
            return frozenset([j])
        changes = {}
        new = []
        for op in BINARY:
            cuts = {}
            for i, node in enumerate(self.n[:n0]):
                if node[0] == op and all((self.boolean(x) for x in node[1:])):
                    cuts[i] = gather(op, node[1]) | gather(op, node[2])
            hidden = set()
            for i in cuts:
                hidden.update((j for j in self.n[i][1:] if j in cuts and consumers[j] == 1))
            for i in hidden:
                del cuts[i]
            while True:
                self.spend(sum((len(q) ** 2 + 1 for q in cuts.values())))
                c = Counter((pair for ids in cuts.values() for pair in combinations(sorted(ids), 2)))
                if not c:
                    break
                (a, b), freq = c.most_common(1)[0]
                if freq <= 1:
                    break
                k = -(len(new) + 1)
                new.append((op, a, b))
                for i, ids in list(cuts.items()):
                    if a in ids and b in ids:
                        cuts[i] = ids - {a, b} | {k}
            changes.update(cuts)
        done = {}

        def convert(i):
            if i in done:
                return done[i]
            op, *args = new[~i] if i < 0 else self.n[i]
            if i in changes:
                r = self.fold(op, [convert(j) for j in sorted(changes[i])])
            elif op in LEAF:
                r = i
            else:
                r = self.intern(op, *map(convert, args))
            done[i] = r
            return r
        roots = list(map(convert, self.roots))
        checks = list(map(convert, self.keep))
        return self.serialize(roots, checks, (done[i] for i in range(n0) if i in done))

    def clear(self):
        self.size.cache_clear()
        self.terms.cache_clear()
        self.improve.cache_clear()


def reuse_booleans(model, *, max_nodes=4096, max_depth=192,
                   max_work=2_000_000, preserve_depth=False):
    """Return an equal or smaller model without mutating the supplied graph.

    The input should already be a valid scalar model. Exceeding an optimization
    limit returns the last accepted graph, possibly the input object itself.
    The returned model can share metadata with the input. Counts exclude leaves.
    Depth is the longest chain of operations. With preserve_depth=True each
    accepted pass must have depth no greater than the preceding one. The work
    budget bounds internal traversal and set operations, not wall-clock time.
    """
    limits = [(max_nodes, 4096), (max_depth, 192), (max_work, 2_000_000)]
    if any(type(n) is not int or not 0 <= n <= cap for n, cap in limits):
        raise ValueError("Limits must be integers from zero to their defaults")
    if not isinstance(preserve_depth, bool):
        raise TypeError("preserve_depth must be a bool")

    def spend(n):
        nonlocal max_work
        max_work -= n
        if max_work < 0:
            raise _Limit

    best = model
    try:
        _preflight(model, max_nodes, max_depth, spend)
        score, depth = _metrics(model, max_nodes, max_depth)
        for _ in range(3):
            start = score
            for mode in ("factor", "extend", "share", "demorgan"):
                stage = _Pass(best, spend, mode == "extend")
                try:
                    if mode == "share":
                        trial = stage.share()
                    else:
                        trial = stage.round(1 if mode == "demorgan" else 9)
                    count, height = _metrics(trial, max_nodes, max_depth)
                    if count < score and (not preserve_depth or height <= depth):
                        best, score, depth = trial, count, height
                finally:
                    stage.clear()
            if start == score:
                break
    except (RecursionError, _Limit):
        pass
    return best
