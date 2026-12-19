"""Bounded factoring of repeated signed literals, including Boolean vetoes.

Signed literals are represented as plus/minus (node index + 1). Treat a
strict comparison as A AND NOT B only if A and B are typed Booleans. No
numeric inequality or floating-point expression is negated or reordered.
"""
from collections import Counter, defaultdict

from portswitch_sr.boolean_reuse import _Pass, _Limit, _preflight, _metrics, LEAF, BOOL


class _Signed(_Pass):
    def __init__(self, model, spend, shared):
        super().__init__(model, spend)
        self.shared = shared
        self.initial = len(self.n)
        self.support = []
        self.height = []
        self.typed = []
        self.consumers = Counter(self.roots + self.keep)
        for op, *args in self.n:
            if op not in LEAF:
                self.consumers.update(args)
        self.refresh()

    def refresh(self):
        while len(self.typed) < len(self.n):
            i = len(self.typed)
            if i >= 8192:
                raise _Limit
            op, *args = self.n[i]
            b = op in BOOL or i in (self.pos, self.zero)
            if op == 'where':
                b = all(self.typed[j] for j in args[1:])
            self.typed.append(b)
            if op in LEAF:
                self.support.append(0)
                self.height.append(0)
            else:
                mask = 1 << i
                for j in args:
                    mask |= self.support[j]
                self.support.append(mask)
                self.height.append(1 + max(self.height[j] for j in args))

    def emit(self, op, *args):
        if op in ('and', 'or') and all(self.typed[j] for j in args):
            if args[0] == args[1]:
                return args[0]
            if (op, *args[::-1]) in self.idx:
                return self.idx[(op, *args[::-1])]
        j = self.intern(op, *args)
        self.refresh()
        return j

    def flatten(self, value, conj):
        """Flatten signed conjunctions or disjunctions, leaving other terms atomic."""
        seen = set()
        result = set()
        stack = [value]
        while stack:
            self.spend(1)
            term = stack.pop()
            if term in seen:
                continue
            seen.add(term)
            if len(seen) > 96:
                return frozenset([value])
            k = abs(term) - 1
            op, *args = self.n[k]
            positive = term > 0
            want_and = positive == conj
            if ((term != value and not self.shared and self.consumers[k] > 1)
                    or op not in ('not', 'and', 'or', 'gt', 'where')
                    or not all(self.typed[j] for j in args)):
                result.add(term)
                continue
            def add(j):
                return (j + 1) if positive else -(j + 1)
            if op == 'not':
                stack.append(-add(args[0]))
            elif op == ('and' if want_and else 'or'):
                stack.extend(map(add, args))
            elif op == 'gt' and want_and:
                stack.extend([add(args[0]), -add(args[1])])
            elif op == 'where' and not want_and and args[2] == self.pos:
                stack.extend([-add(args[0]), add(args[1])])
            else:
                result.add(term)
        return frozenset(result)

    def opposite(self, a, b):
        """Require an exact opposite up to zero sign. Only comparisons consume it."""
        x, y = self.n[a], self.n[b]
        if x[0] == y[0] == 'literal':
            return float(x[1]) == -float(y[1])
        for node, other in [(x, b), (y, a)]:
            if node[0] == 'sub' and self.n[node[1]] in (
                    ('literal', '0.0'), ('literal', '-0.0')) and node[2] == other:
                return True
            if node[0] == 'mul':
                for i in (1, 2):
                    if self.n[node[i]] == ('literal', '-1.0') and node[3-i] == other:
                        return True
        return False

    def band(self, k):
        # (-u > x) OR (x > u) = |x| > u. The interior uses u > |x|.
        # No assumption on sign or finiteness of u. Ties stay strict.
        op, *args = self.n[k]
        if op == 'where' and args[1] == self.pos:
            op, args = 'or', [args[0], args[2]]
        if op not in ('or', 'and'):
            return k
        for a, b in (args, args[::-1]):
            x, y = self.n[a], self.n[b]
            if x[0] != 'gt' or y[0] != 'gt' or x[2] != y[1]:
                continue
            if self.opposite(x[1], y[2]):
                mag = self.emit('abs', x[2])
                temp = self.emit('gt', mag, y[2]) if op == 'or' else self.emit('gt', x[1], mag)
                if self.height[temp] <= self.height[k]:
                    return temp
        return k

    def merge(self, conj, values):
        """Use a single comparison for positive AND negative, dual selector for OR."""
        self.spend(1 + len(values))
        if any(-k in values for k in values):
            return self.zero if conj else self.pos
        plain = sorted(k - 1 for k in values if k > 0)
        negative = sorted(-k - 1 for k in values if k < 0)

        def build(op, args):
            while len(args) > 1:
                args.sort(key=lambda j: self.height[j])
                a, b = args[:2]
                args[:2] = [self.emit(op, a, b)]
            return args[0]

        if not plain and not negative:
            return self.pos if conj else self.zero
        if plain:
            p = build('and' if conj else 'or', plain)
            if not negative:
                return p
        q = build('or' if conj else 'and', negative)
        if not plain:
            return self.emit('not', q)
        return self.emit('gt', p, q) if conj else self.emit('where', q, p, self.pos)

    def best(self, k, conj):
        outer = self.flatten(k+1, conj)
        if not 2 <= len(outer) <= 24:
            return k
        groups = {x: self.flatten(x, not conj) for x in sorted(outer)}
        # Group summands with a common factor. Try maximal common sets as
        # well as the factors shared by larger subsets.
        members = defaultdict(set)
        for item, literals in groups.items():
            for literal in literals:
                members[literal].add(item)
        options = sorted(set(tuple(sorted(g)) for g in members.values() if len(g) > 1))
        result = k
        for group in options:
            common = frozenset.intersection(*(groups[g] for g in group))
            residuals = {self.merge(not conj, groups[g] - common) + 1 for g in group}
            body = self.merge(conj, residuals)
            factored = self.merge(not conj, common | {body+1})
            trial = self.merge(conj, outer.difference(group) | {factored+1})
            if (self.height[trial] <= self.height[k] and
                    self.support[trial].bit_count() < self.support[result].bit_count()):
                result = trial
        return result

    def run(self):
        ids = []
        for i, (op, *args) in enumerate(self.n[:self.initial]):
            if op in LEAF:
                ids.append(i)
                continue
            j = self.emit(op, *(ids[k] for k in args))
            j = self.band(j)
            if op in ('or', 'and', 'gt', 'where') and self.typed[j]:
                j = self.best(self.best(j, False), True)
            ids.append(j)
        return self.serialize([ids[i] for i in self.roots], [ids[i] for i in self.keep], ids)


def dual_factor(model, *, max_work=300000):
    if type(max_work) is not int or not 0 <= max_work <= 300000:
        raise ValueError('Invalid work cap')

    def spend(n):
        nonlocal max_work
        max_work -= n
        if max_work < 0:
            raise _Limit

    best = model
    try:
        _preflight(best, 4096, 192, spend)
        size, height = _metrics(best, 4096, 192)
        for shared in (False, True):
            worker = _Signed(best, spend, shared)
            try:
                trial = worker.run()
            finally:
                worker.clear()
            rank, depth = _metrics(trial, 4096, 192)
            if rank >= size or depth > height:
                continue
            if worker.keep:
                from portswitch_sr.compact import _kernel
                if _kernel(trial)[1]['repeated_nodes'] < _kernel(best)[1]['repeated_nodes']:
                    continue
            best, size, height = trial, rank, depth
    except (_Limit, RecursionError):
        pass
    return best


def polish(model):
    """Try three rounds, without expanding the graph or disturbing inverse stages."""
    from portswitch_sr.boolean_reuse import reuse_booleans
    from portswitch_sr.branch_facts import restrict_branches
    from portswitch_sr.export import _graph
    from portswitch_sr.logic_cones import reduce_cones

    try:
        size, height = _metrics(model, 4096, 192)
        if any(node[0] == 'inv' for node in _graph(model)[0]):
            return model
        for _ in range(3):
            trial = dual_factor(model)
            trial = reduce_cones(trial, levels=5)
            trial = reuse_booleans(trial, preserve_depth=True)
            trial = restrict_branches(trial)
            rank, depth = _metrics(trial, 4096, 192)
            if rank >= size or depth > height:
                break
            model, size, height = trial, rank, depth
    except (_Limit, RecursionError):
        pass
    return model


def polished_kernel(reduced):
    """Accept simplify(model). Return graph, C99 source, and kernel report."""
    from portswitch_sr.compact import _kernel, _pack_shared, factored_kernel

    original = factored_kernel(reduced)
    graph, _, report = original
    if report['repeated_nodes']:
        return original
    smaller = polish(graph)
    if smaller is graph:
        return original
    packed = _pack_shared(smaller)
    source, info = _kernel(packed, short_first=True, coded=True)
    return packed, source, info
