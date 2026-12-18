"""A single terminal library for every port count. No topology dispatch."""
import math
import re
from dataclasses import dataclass
import numpy as np


def _real64(values, field):
    """Keep the NPZ values exact when converting to the kernel input type."""
    if values.dtype.kind not in "biuf":
        raise ValueError(f"{field} must contain real numeric values")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        result = values.astype(np.float64, copy=False)
        if not np.isfinite(result).all():
            raise ValueError(f"{field} must contain finite binary64 values")
        # In particular, comparing an int64 directly to float64 can round
        # both operands to the same float. Compare in the original dtype.
        if (values.dtype.itemsize > 8 or
                (values.dtype.kind in "iu" and values.dtype.itemsize == 8)):
            if not np.array_equal(result.astype(values.dtype), values):
                raise ValueError(f"{field} would lose precision in binary64")
    return result


def _column_names(values, field):
    if values.ndim != 1 or values.dtype.kind != "U":
        raise ValueError(f"{field} must be a one-dimensional Unicode array")
    return values.tolist()


@dataclass(frozen=True)
class Trace:
    X: np.ndarray
    names: list
    y: np.ndarray
    channels: list
    group: np.ndarray
    time: np.ndarray | None = None

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as a:
            required = {"X", "names", "y", "channels", "group"}
            if len(a.files) != len(set(a.files)) or not required.issubset(a.files):
                raise ValueError("Expected an NPZ with unique X, names, y, channels and group fields")
            x, names = _real64(a['X'], "X"), _column_names(a['names'], "names")
            y, channels = a['y'], _column_names(a['channels'], "channels")
            groups = a['group']
            time = _real64(a['time'], "time") if 'time' in a else None
        if time is not None and time.shape != groups.shape:
            raise ValueError("Expected aligned finite timestamps")
        if x.ndim != 2 or not x.size or x.shape[1] != len(names):
            raise ValueError("Expected a finite, nonempty input matrix")
        if (y.dtype.kind not in 'iuf' or y.shape != (len(x), len(channels))
                or not np.isin(y, [-1, 0, 1]).all()):
            raise ValueError("Expected signed targets [-1 diode, 0 off, +1 IGBT]")
        if (groups.shape != (len(x),) or not len(channels) or len(set(names)) != len(names)
                or groups.dtype.kind not in 'biufU'
                or (groups.dtype.kind == 'f' and not np.isfinite(groups).all())):
            raise ValueError("Inconsistent channel, group or column metadata")
        if channels != [f"S{j+1}" for j in range(len(channels))]:
            raise ValueError("Order outputs as S1 through Sn")
        for k, name in enumerate(names):
            if not re.fullmatch(r'G[1-9]\d*|vfvd|[A-Za-z][A-Za-z0-9_]*_prev(?:[2-9]|[1-9]\d+)?', name):
                raise ValueError(f"Only current gates, vfvd and completed histories allowed: {name}")
            state = re.fullmatch(r's(\d+)_prev\d*', name)
            if state:
                if 'S'+state[1] not in channels:
                    raise ValueError(f"State history refers to an unknown channel: {name}")
                if not np.isin(x[:, k], [0, 1, 2]).all():
                    raise ValueError("State memory uses 0 off, 1 diode, 2 IGBT")
            if name == 'vfvd' and (x[:, k] < 0).any():
                raise ValueError("Forward voltage drop must be nonnegative")
        # Keep the nonnegative codes in the entire public model API.
        states = np.where(y == 1, 2, -y).astype(np.int8)
        return cls(x, names, states, channels, groups, time)

    def split(self, fraction=0.2, blocks=10):
        if not 0 < fraction < 1:
            raise ValueError("Validation fraction must be in (0,1)")
        validation = np.zeros(len(self.X), dtype=bool)
        for group in np.unique(self.group):
            idx = np.flatnonzero(self.group == group)
            if len(idx) < 2 or np.any(np.diff(idx) != 1):
                raise ValueError("Each ordered trace needs one contiguous group of at least two rows")
            # The tail of a gate-blocking trace can contain only OFF labels.
            # Reserve whole time windows throughout the trajectory instead.
            if blocks < 1:
                raise ValueError("Expected a positive block count")
            for block in np.array_split(idx, min(blocks, max(1,len(idx)//10))):
                validation[block[-max(1, int(len(block)*fraction)):]] = True
        if not validation.any() or validation.all():
            raise ValueError("Empty training or validation split")
        return validation


def op(name, *args):
    return (name, *args)


def freeze(expr):
    return tuple(map(freeze, expr)) if isinstance(expr, (list, tuple)) else expr


def cost(e):
    return 1 + sum(map(cost, e[1:])) if isinstance(e, (list, tuple)) else 1


def depth(e):
    return 1 + max(map(depth, e[1:])) if isinstance(e, (list, tuple)) else 1


def evaluate(e, env):
    if isinstance(e, str):
        return env[e]
    if isinstance(e, (int, float)) and math.isfinite(e):
        # Match the binary64 literals used in the exported scalar kernels.
        return float(e)
    name, *args = e
    v = [evaluate(a, env) for a in args]
    if name == 'inv' and len(v) == 1:
        if not np.all(np.isfinite(v[0]) & (np.asarray(v[0]) > 0)):
            raise ValueError("Expected a finite positive denominator")
        return np.divide(1., v[0])
    functions = {
        'signbit': np.signbit,
        'where': lambda c, a, b: np.where(c > .5, a, b),
        'add': np.add, 'sub': np.subtract, 'mul': np.multiply,
        'abs': np.abs, 'pos': lambda a: a > 0, 'neg': lambda a: a < 0,
        'gt': np.greater, 'not': lambda a: np.less_equal(a, .5),
        'and': lambda a, b: (a > .5) & (b > .5),
        'or': lambda a, b: (a > .5) | (b > .5),
    }
    if name not in functions:
        raise ValueError(f"Unknown operator {name}")
    return np.asarray(functions[name](*v), dtype=float)


def predict(model, X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(model['inputs']) or not np.isfinite(X).all():
        raise ValueError("Check dimensions and finite inputs")
    if 'bindings' in model:
        from .export import _graph
        _graph(model)
        # Bound working memory for a long trajectory with many intermediates.
        out = np.empty((len(X), len(model['channels'])), dtype=np.int8)
        for k in range(0, len(X), 4096):
            out[k:k+4096] = _predict(model, X[k:k+4096])
        return out
    return _predict(model, X)


def _predict(model, X):
    env = dict(zip(model['inputs'], X.T))
    for name, expr in model.get('bindings', ()):
        env[name] = evaluate(expr, env)
    out = np.column_stack([np.broadcast_to(evaluate(e, env), len(X)) for e in model['rules']])
    if not np.isin(out, (0, 1, 2)).all():
        raise ValueError("Nonphysical output state")
    return out.astype(np.int8)


def model_cost(model):
    """Tree size for independent rules, distinct scalar nodes for shared graphs."""
    if 'bindings' in model:
        from .export import _graph
        return len(_graph(model)[0])
    return sum(map(cost, model['rules']))


def terminals(names, n, *, eps_i=0., eps_u=0., ith=0., qmin=0., alpha=(1.,),
              state_memory=True):
    """Generate symbolic terminals. All numeric parameters fixed before fitting."""
    if min(eps_i, eps_u, ith, qmin) < 0 or not alpha or not all(
        math.isfinite(x) for x in [eps_i, eps_u, ith, qmin, *alpha]
    ):
        raise ValueError("Check finite parameters, nonnegative thresholds and nonempty alpha")
    vf = 'vfvd' if 'vfvd' in names else 0.
    def polar(q, threshold, eps):
        bound = op('add', threshold, eps) if eps else threshold
        if bound == 0:
            return op('pos', q), op('neg', q)
        return op('gt', q, bound), op('gt', op('sub', 0, q), bound)

    def slope(raw, eps):
        hat = raw
        for r, a in enumerate(alpha, 1):
            before = raw if r == 1 else raw+str(r)
            older = raw+str(r+1)
            if older not in names:
                raise ValueError(f"Missing history {older} for requested extrapolation")
            diff = op('sub', before, older)
            hat = op('add', hat, diff if a == 1 else op('mul', float(a), diff))
        yield from polar(hat, 0, eps)
        yield from polar(op('sub', raw, raw+'2'), 0, eps)
        yield op('gt', op('abs', hat), op('abs', raw))
        if eps:
            yield op('gt',op('abs',hat),eps)
        yield op('and', op('neg', op('mul', raw, hat)), op('gt', op('abs', hat), eps+qmin))

    for j in range(1, n+1):
        gate, i, u, s = f'G{j}', f'ice{j}_prev', f'vce{j}_prev', f's{j}_prev'
        g = op('pos', gate) if gate in names else 0
        if g:
            yield g
        if gate+'_prev' in names:
            yield op('pos', gate+'_prev')
        if state_memory and s in names:
            t = op('gt', s, 1)
            yield t
            yield op('and', op('pos', s), op('not', t))
            yield op('not', op('pos', s))
        if i not in names or u not in names:
            raise ValueError(f"Expected device-oriented {i} and {u}")
        pi, ni = polar(i, ith, eps_i)
        pu, nu = polar(u, vf, eps_u)
        yield from (pi, ni, pu, nu)
        if eps_i or ith:
            yield from polar(i, 0, 0)
        yield from polar(u, 0, 0)
        if g:
            yield op('and', g, pu)
            yield op('or', op('not', g), ni)
        # Diode ON and OFF evidence is already supplied by nu and pi.
        yield from slope(i, eps_i)
        yield from slope(u, eps_u)
    for name in names:
        if re.fullmatch(r'io\d*_prev', name):
            yield from polar(name, 0, eps_i)
            yield from slope(name, eps_i)


def metrics(y, pred):
    if y.shape != pred.shape or not y.size:
        raise ValueError("Unequal or empty state matrices")
    xerr = int(np.count_nonzero((y > 0) != (pred > 0)))
    serr = int(np.count_nonzero(y != pred))
    return dict(labels=y.size, x_errors=xerr, s_errors=serr,
                x=100*(1-xerr/y.size), s=100*(1-serr/y.size))


def replay(model, data):
    if model['inputs'] != data.names or model['channels'] != data.channels:
        raise ValueError("Input or output schema mismatch")
    pred = predict(model, data.X)
    return _scores(data, pred)


def _scores(data, pred):
    scores = metrics(data.y, pred)
    scores['by_group'] = {str(g): metrics(data.y[data.group == g], pred[data.group == g])
                          for g in np.unique(data.group)}
    scores['gate_violations'] = sum(
        int(np.count_nonzero((pred[:, j] == 2) &
            (data.X[:, data.names.index(g)] <= 0 if g in data.names else True)))
        for j, g in enumerate(f'G{k+1}' for k in range(len(data.channels))))
    return scores



def recursive_replay(model, data):
    return _scores(data, recursive_predictions(model, data))


def recursive_predictions(model, data):
    """Sequential path-state feedback, still using recorded electrical histories."""
    import importlib.util
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from .export import export
    if model['inputs'] != data.names or model['channels'] != data.channels:
        raise ValueError("Input or output schema mismatch")
    # Only load the checked numeric kernel we just generated in a new directory.
    with TemporaryDirectory() as temp:
        kernel = export(model, Path(temp)) / "model.py"
        spec = importlib.util.spec_from_file_location("_portswitch_step", kernel)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        step = module.step
        slots = []
        for pos, name in enumerate(data.names):
            match = re.fullmatch(r's([1-9]\d*)_prev(\d*)', name)
            if match:
                j = int(match[1])-1
                if j >= len(data.channels):
                    raise ValueError("State history refers to an unknown channel")
                slots.append((pos, j, int(match[2] or 1)))
        out = np.empty_like(data.y)
        for k, row in enumerate(data.X):
            x = row.copy()
            if k == 0 or data.group[k] != data.group[k-1]:
                start = k
            for position, j, lag in slots:
                if k-start >= lag:
                    x[position] = out[k-lag, j]
            out[k] = step(x)
    return out
