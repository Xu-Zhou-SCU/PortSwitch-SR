"""Optional PySR islands. Import lazily so exported rules need no Julia."""
import ast
import math
import numpy as np
from .physics import op, evaluate


def translate(text, symbols):
    """Parse only our own arithmetic and logical nodes, never execute text."""
    def visit(node):
        if isinstance(node, ast.Name) and node.id in symbols:
            return symbols[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and math.isfinite(node.value):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return op("sub", 0, visit(node.operand))
        if isinstance(node, ast.BinOp):
            names = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul'}
            if type(node.op) in names:
                return op(names[type(node.op)], visit(node.left), visit(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            f = {'psand':'and', 'psor':'or', 'psnot':'not', 'psgt':'gt',
                 'pspos':'pos', 'psneg':'neg', 'abs':'abs'}.get(node.func.id)
            if f and len(node.args) == (2 if f in ('and','or','gt') else 1):
                return op(f, *(visit(a) for a in node.args))
        raise ValueError(f"Unsupported operator in {text!r}")
    return visit(ast.parse(text, mode='eval').body)


def sample_rows(env, y, indices, seed, limit, edge_sampling):
    """Sample only fitted indices, optionally reserving half of each class for edges."""
    if len(indices) <= limit:
        return indices
    rng = np.random.default_rng(seed)
    changed = np.zeros(len(indices), dtype=bool)
    if edge_sampling:
        for name in env:
            if name.startswith('G') and name[1:].isdigit() and name+'_prev' in env:
                changed |= (env[name][indices] > 0) != (env[name+'_prev'][indices] > 0)
    selected = []
    for b in (0, 1):
        mask = y[indices] == b
        quota = min(int(mask.sum()), limit//2)
        if edge_sampling:
            edges = np.flatnonzero(mask & changed)
            chosen = rng.choice(edges, min(quota//2, len(edges)), replace=False)
            mask[chosen] = False
            selected.append(indices[chosen])
            quota -= len(chosen)
        selected.append(rng.choice(indices[mask], quota, replace=False))
    return np.concatenate(selected)


def islands(env, expressions, y, indices, seed, iterations, *, limit=4096, edge_sampling=False):
    """Stratified by label for rare events. Pareto replay uses full trace counts."""
    from pysr import PySRRegressor
    import sympy as sp
    indices = sample_rows(env, y, indices, seed, limit, edge_sampling)
    if len(np.unique(y[indices])) < 2:
        return []
    # Give PySR both physical predicates and the real leaves that they use.
    sym = {f'z{k}': e for k, e in enumerate(dict.fromkeys(expressions))}
    X = np.column_stack([np.broadcast_to(evaluate(e, env), len(y))[indices] for e in sym.values()])
    funcs = {f: sp.Function(f) for f in ('psand','psor','psnot','pspos','psneg','psgt')}
    sr = PySRRegressor(
        niterations=iterations, populations=4, population_size=32, ncycles_per_iteration=50,
        maxsize=21, maxdepth=8, precision=64, parallelism="serial",
        random_state=seed, deterministic=True, progress=False, verbosity=0,
        temp_equation_file=True, delete_tempfiles=True,
        optimizer_algorithm="NelderMead", optimizer_iterations=8,
        binary_operators=["+", "-", "*",
            "psand(x,y) = ((x>0.5) & (y>0.5)) ? one(x) : zero(x)",
            "psor(x,y) = ((x>0.5) | (y>0.5)) ? one(x) : zero(x)",
            "psgt(x,y) = x>y ? one(x) : zero(x)"],
        unary_operators=["abs", "psnot(x) = x>0.5 ? zero(x) : one(x)",
            "pspos(x) = x>0 ? one(x) : zero(x)", "psneg(x) = x<0 ? one(x) : zero(x)"],
        extra_sympy_mappings=funcs,
        elementwise_loss="loss(x, y) = ((x > 0.5) == (y > 0.5)) ? 0.0 : 1.0")
    sr.fit(X, y[indices].astype(float), variable_names=list(sym))
    return [op('gt', translate(eq, sym), .5) for eq in sr.equations_.equation]
