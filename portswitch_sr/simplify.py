"""Value-preserving simplification on the scalar PortSwitch-SR expression DAG."""
from copy import deepcopy
from functools import lru_cache
from collections import Counter
import math

from portswitch_sr.export import _graph


BOOLEAN = frozenset(('and', 'or', 'not', 'gt', 'neg', 'pos', 'signbit'))
DUAL = {'and':'or', 'or':'and'}


class Circuit:
    def __init__(self, aggressive=False):
        self.nodes = []
        self.index = {}
        self.aggressive = aggressive
        self.zero = self.intern('literal', '0.0')
        self.one = self.intern('literal', '1.0')
        self.half = self.intern('literal', '0.5')
        self.implies = lru_cache(maxsize=100000)(self._implies)
        self.terms = lru_cache(maxsize=50000)(self._terms)
        self.interval = lru_cache(maxsize=50000)(self._interval)
        self.assume = lru_cache(maxsize=50000)(self._assume)

    def intern(self, *node):
        if node not in self.index:
            self.index[node] = len(self.nodes)
            self.nodes.append(node)
        return self.index[node]

    def num(self, k):
        n = self.nodes[k]
        return float(n[1]) if n[0] == 'literal' else None

    def boolean(self, k):
        # Negative zero is a distinct literal. It must not escape as a boolean result.
        return k in (self.zero,self.one) or self.nodes[k][0] in BOOLEAN

    def complement(self, k):
        if k == self.one: return self.zero
        if k == self.zero: return self.one
        n = self.nodes[k]
        if n[0] == 'not' and self.boolean(n[1]): return n[1]
        return self.intern('not', k)

    def truth(self, k):
        if self.boolean(k): return k
        n = self.nodes[k]
        if n[0]=='literal': return int(self.num(k) > .5)
        if n[0]=='where':
            a,b = self.num(n[2]),self.num(n[3])
            if a is not None and b is not None:
                if (a>.5)==(b>.5): return int(a>.5)
                v = self.truth(n[1])
                return v if a>.5 else self.complement(v)
        # Numeric 'not' uses <= .5 and is not a complement on NaN.
        return self.intern('gt', k, self.half)

    def _interval(self, k):
        n=self.nodes[k]
        if n[0] in ('pos','neg'): return n[1],n[0]=='pos',0.
        if n[0]=='gt':
            a,b=n[1:]
            if self.num(b) is not None: return a,True,self.num(b)
            if self.num(a) is not None: return b,False,self.num(a)
        return None

    def _terms(self, op, k):
        n=self.nodes[k]
        if n[0]!=op: return frozenset((k,))
        return self.terms(op,n[1]) | self.terms(op,n[2])

    def _implies(self, x, y):
        if x==y or x==self.zero or y==self.one: return True
        a,b=self.nodes[x],self.nodes[y]
        if a[0]=='not' and b[0]=='not' and self.boolean(a[1]) and self.boolean(b[1]):
            return self.implies(b[1],a[1])
        if b[0]=='not' and self.boolean(b[1]):
            q=self.nodes[b[1]]
            if a[0]=='gt' and q[0]=='gt' and a[1:]==q[:0:-1]:return True
            v,w=self.interval(x),self.interval(b[1])
            if v and w and v[0]==w[0] and v[1]!=w[1]:
                return v[2]>=w[2] if v[1] else w[2]>=v[2]
        v,w=self.interval(x),self.interval(y)
        if v and w:
            if v[0]==w[0] and v[1]==w[1]:
                return v[2]>=w[2] if v[1] else v[2]<=w[2]
            # Opposite half-lines both imply the corresponding magnitude test.
            if self.nodes[w[0]]==('abs',v[0]) and w[1]:
                return (v[2] if v[1] else -v[2])>=w[2]
        if b[0]=='and': return all(self.implies(x,t) for t in b[1:])
        if a[0]=='or': return all(self.implies(t,y) for t in a[1:])
        if a[0]=='and' and any(self.implies(t,y) for t in a[1:]): return True
        if b[0]=='or' and any(self.implies(x,t) for t in b[1:]): return True
        return False

    def basic(self,op,a,b):
        if a==b:return a
        if op=='and':
            if self.implies(a,b):return a
            if self.implies(b,a):return b
            if self.implies(a,self.complement(b)) or self.implies(b,self.complement(a)):
                return self.zero
        else:
            if self.implies(a,b):return b
            if self.implies(b,a):return a
            if self.implies(self.complement(a),b) or self.implies(self.complement(b),a):
                return self.one
            x,y=self.nodes[a],self.nodes[b]
            if {x[0],y[0]}=={'pos','neg'} and x[1]==y[1]:
                return self.intern('pos',self.intern('abs',x[1]))
        return self.intern(op,min(a,b),max(a,b))

    def _assume(self,k,fact,depth):
        if self.implies(fact,k):return self.one
        if self.implies(fact,self.complement(k)):return self.zero
        n=self.nodes[k]
        if depth and n[0] in DUAL:
            return self.basic(n[0],*(self.assume(x,fact,depth-1) for x in n[1:]))
        if depth and n[0]=='not' and self.boolean(n[1]):
            return self.complement(self.assume(n[1],fact,depth-1))
        return k

    def fold(self,op,items):
        items=sorted(items)
        value=self.one if op=='and' else self.zero
        for item in items: value=self.basic(op,value,item)
        return value

    def logic(self,op,a,b):
        a,b=self.truth(a),self.truth(b)
        if self.aggressive:
            # a & b = a & b[a=true], a | b = a | b[a=false].
            # Simplify sequentially, never under mutually circular assumptions.
            depth=self.aggressive
            b=self.assume(b,a if op=='and' else self.complement(a),depth)
            a=self.assume(a,b if op=='and' else self.complement(b),depth)
        root=self.basic(op,a,b)
        if self.nodes[root][0]!=op or root in (a,b):return root
        dual=DUAL[op]
        left=self.terms(dual,a)
        right=self.terms(dual,b)
        shared=left & right
        if shared:
            rest=self.basic(op,self.fold(dual,left-shared),self.fold(dual,right-shared))
            return self.basic(dual,self.fold(dual,shared),rest)
        return root

    def gt(self,a,b):
        if a==b:return self.zero
        x,y=self.num(a),self.num(b)
        if x is not None and y is not None:return int(x>y)
        if self.boolean(a) and y is not None:
            return self.one if y<0 else self.zero if y>=1 else a
        if self.boolean(b) and x is not None:
            return self.one if x>1 else self.zero if x<=0 else self.complement(b)
        if self.boolean(a) and self.boolean(b): return self.logic('and',a,self.complement(b))
        p,q=self.nodes[a],self.nodes[b]
        if p[0]=='where' and y is not None:
            l,r=self.num(p[2]),self.num(p[3])
            if l is not None and r is not None:
                return self.choose(p[1],int(l>y),int(r>y))
        if y==.5: return self.truth(a)
        if y==0:
            if p[0]=='sub':return self.gt(p[1],p[2])
            return self.intern('pos',a)
        if x==0:
            if q[0]=='abs':return self.zero
            if q[0]=='sub':return self.gt(q[2],q[1])
            return self.intern('neg',b)
        return self.intern('gt',a,b)

    def choose(self,c,t,f):
        if t==f:return t
        n=self.nodes[c]
        if n[0]=='literal':return t if self.num(c)>.5 else f
        if self.boolean(c):
            if n[0]=='not' and self.boolean(n[1]):c,t,f=n[1],f,t
            left,right=self.nodes[t],self.nodes[f]
            if left[0]=='where' and left[1]==c:t=left[2]
            if right[0]=='where' and right[1]==c:f=right[3]
        if self.boolean(t) and self.boolean(f):
            test=self.truth(c)
            if t==self.one and f==self.zero:return test
            if f==self.one and t==self.zero:return self.complement(test)
            if t==self.one:return self.logic('or',test,f)
            if f==self.zero:return self.logic('and',test,t)
            if t==self.zero:return self.logic('and',self.complement(test),f)
            if f==self.one:return self.logic('or',self.complement(test),t)
        return self.intern('where',c,t,f)

    def visit(self,op,*xs):
        if op in DUAL:return self.logic(op,*xs)
        if op=='where':return self.choose(*xs)
        if op=='gt':return self.gt(*xs)
        if op=='pos':return self.gt(xs[0],self.zero)
        if op=='neg':return self.gt(self.zero,xs[0])
        if op=='not':
            x=self.num(xs[0])
            return int(x<=.5) if x is not None else self.complement(xs[0])
        if op=='signbit':
            if self.boolean(xs[0]):return self.zero
            value=self.num(xs[0])
            if value is not None:return int(math.copysign(1.,value)<0)
        if op=='abs' and (self.boolean(xs[0]) or self.nodes[xs[0]][0]=='abs'):return xs[0]
        if op=='mul' and all(self.boolean(x) for x in xs):return self.logic('and',*xs)
        return self.intern(op,*xs)

    def rewrite(self,model):
        raw,outputs=_graph(model)
        # Sign-sensitive paths end only at genuine boolean barriers. In particular
        # where/and/or eagerly evaluate both operands, and inv is never dropped.
        protected=set(outputs)
        for j in range(len(raw)-1,-1,-1):
            op,*kids=raw[j]
            if op=='signbit' or (j in protected and op not in BOOLEAN and op not in ('literal','input')):
                protected.update(kids)
        mapped=[]; anchors=[]
        for j,(op,*children) in enumerate(raw):
            value=self.intern(op,*children) if op in ('input','literal') else self.visit(op,*(mapped[k] for k in children))
            if j not in protected and op in ('add','sub','mul'):
                a,b=map(mapped.__getitem__,children)
                # No reassociation. Signed zeros are observationally equal only
                # in the cone above. Exclude any direct or indirect signbit use.
                if op in ('add','sub') and self.num(b)==0.:value=a
                elif op=='add' and self.num(a)==0.:value=b
                elif op=='mul' and b==self.one:value=a
                elif op=='mul' and a==self.one:value=b
            mapped.append(value)
            # Every inverse is validated eagerly even if its value is no longer used.
            if op=='inv': anchors.append(value)
        roots=[mapped[k] for k in outputs]
        live=set(roots+anchors)
        counts=Counter(roots+anchors)
        for i in range(len(self.nodes)-1,-1,-1):
            node=self.nodes[i]
            if i in live and node[0] not in ('literal','input'):
                live.update(node[1:]);counts.update(node[1:])
        env={}; binds=[]; reserved=set(model['inputs']) | set(model['channels'])
        for k,n in enumerate(self.nodes):
            if k not in live:continue
            op=n[0]
            if op=='literal':env[k]=float(n[1]);continue
            if op=='input':env[k]=model['inputs'][n[1]];continue
            expr=[op]+[env[t] for t in n[1:]]
            if counts[k]>1 or op=='inv':
                name=f'logic_{len(binds)}'
                while name in reserved:name+='x'
                binds.append([name,expr]);reserved.add(name);env[k]=name
            else:env[k]=expr
        out=deepcopy(model)
        out.update(format='portswitch-sr/2',bindings=binds,rules=[env[k] for k in roots])
        _graph(out)
        return out


def _reduce(model):
    """Return a separate model. Choose by static graph complexity only."""
    best=deepcopy(model)
    def cost(m):
        nodes,_=_graph(m)
        return sum(n[0] not in ('literal','input') for n in nodes),len(nodes)
    baseline=cost(best)
    for depth in (0,2,5):
        circuit=Circuit(depth)
        try:
            trial=circuit.rewrite(best)
            rank=cost(trial)
        except RecursionError:
            # A long chain of shallow bindings may exceed the interpreter
            # stack after inlining. Keep the last validated representation.
            continue
        finally:
            for name in ('implies', 'terms', 'interval', 'assume'):
                getattr(circuit,name).cache_clear()
                delattr(circuit,name)
        if rank<baseline:
            best,baseline=trial,rank
    return best

def simplify(model):
    """Try a guarded finite-input rewrite and retain the smaller exact DAG."""
    from .zero_guard import rewrite_zero
    baseline = _reduce(model)
    if not model.get('bindings'):
        return baseline

    bindings = []
    changed = False
    for key, expr in model['bindings']:
        trial = expr
        if isinstance(expr, (list, tuple)) and expr[0] == 'where':
            # Use a shared outer veto when several alternatives can only
            # affect zero. A single negative-zero test needs just one ray.
            nested = isinstance(expr[3], (list, tuple)) and expr[3][0] == 'where'
            try:
                trial = rewrite_zero(expr, model['inputs'], 'split' if nested else 'ray')
            except RecursionError:
                return baseline
        changed |= trial is not expr
        bindings.append([key, trial])
    if not changed:
        return baseline
    try:
        candidate = _reduce(dict(model, bindings=bindings))
    except RecursionError:
        return baseline

    def operations(graph):
        nodes, _ = _graph(graph)
        return sum(node[0] not in ('input', 'literal') for node in nodes)

    return candidate if operations(candidate) < operations(baseline) else baseline
