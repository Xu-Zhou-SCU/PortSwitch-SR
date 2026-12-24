"""Real-valued floating-point scalar reduction of a two-current-mode port model.

No data paths, sample indices, port pairing, phase order or target labels are used
by the compiler or predictor. Fit requires NumPy + SciPy. Runtime uses NumPy only.
Columns of g,gp,v,v2,i,i2 are aligned ports. vf,dc,dc2 have shape (rows,1).
g = gate now, gp = previous gate. v,i,dc are the previous completed sample.
The suffix 2 denotes two steps ago. vf is the known nonnegative drop scale.
State codes: 0 open, 1 diode, 2 controlled conduction.
"""
import math
from itertools import product
import numpy as np

__all__ = ["fit", "compile_model", "reconstruct_older", "predict", "feedback", "make_step"]


def _components(projector, tol):
    """Find disjoint rank-one voltage supports via the basis-invariant projector."""
    left = set(range(len(projector)))
    while left:
        stack = [min(left)]
        block = set()
        while stack:
            k = stack.pop()
            if k in block:
                continue
            block.add(k)
            left.remove(k)
            stack.extend(int(j) for j in np.flatnonzero(abs(projector[k]) > tol)
                         if int(j) in left)
        ids = sorted(block)
        section = projector[np.ix_(ids, ids)]
        pivot = int(np.argmax(np.diag(section)))
        if section[pivot, pivot] <= tol:
            raise ValueError("unsupported fixed voltage port")
        a = section[:, pivot] / np.sqrt(section[pivot, pivot])
        if not np.allclose(section, np.outer(a, a), rtol=0, atol=tol):
            raise ValueError("voltage support is not rank one")
        yield ids, a


def compile_model(parameters, *, tol=1e-8):
    """Compile fitted coefficients into JSON-compatible local scalar factors.

    No configuration labels are needed. Tables enumerate all possible *local*
    conductance combinations only, independently of observations.
    """
    required = ("N", "Q", "bias", "G", "B", "plane", "J", "h", "R", "dt", "frequency")
    if not 0 < tol < 1 or any(k not in parameters for k in required):
        raise ValueError("invalid tolerance or incomplete input coefficients")
    c = {k: np.asarray(parameters[k], dtype=float) for k in required}
    if not all(np.isfinite(x).all() for x in c.values()):
        raise ValueError("non-finite coefficients")
    N, Q, bias = c["N"], c["Q"], c["bias"]
    G, B = c["G"], c["B"]
    if N.ndim != 2 or not len(N) or c["plane"].shape != (2, 2) or c["J"].shape != (2, 2):
        raise ValueError("invalid projection or rotation dimensions")
    if Q.shape != (N.shape[1], 2) or bias.shape != (len(N),):
        raise ValueError("expected exactly two independent current modes")
    if G.shape != (3,) or B.shape != (3,) or G[0] <= 0 or np.any(G[1:] <= G[0]):
        raise ValueError("expected off branch and two more conductive branches")
    if not np.allclose(N.T @ N, np.eye(N.shape[1]), rtol=0, atol=tol):
        raise ValueError("voltage directions must be orthonormal")
    if not np.allclose(Q.T @ Q, np.eye(2), rtol=0, atol=tol):
        raise ValueError("current directions must be orthonormal")
    if not np.allclose(c["plane"], np.eye(2), rtol=0, atol=tol):
        raise ValueError("oscillator must span both current modes")
    orient = float(np.sign(c["J"][1, 0]))
    if not orient or not np.allclose(c["J"], [[0, -orient], [orient, 0]], rtol=0, atol=tol):
        raise ValueError("expected a planar rotation")
    h, R = float(c["h"]), float(c["R"])
    angle = orient * math.tau * float(c["dt"]) * float(c["frequency"])
    if h <= 0 or R < 0 or c["dt"] <= 0 or c["frequency"] <= 0 or not 0 < abs(angle) < math.pi:
        raise ValueError("invalid time step, damping or frequency")
    bounds = (B[0] - B[1:]) / (G[1:] - G[0])
    if bounds[0] > 0 or bounds[1] < 0:
        raise ValueError("conduction thresholds must bracket zero")
    T = N @ Q
    blocks, embedding, directions = [], [], []
    for ids, a in _components(N @ N.T, tol):
        if len(ids) > 8:
            raise ValueError("too many local ports for bounded factor table")
        local = np.array(list(product(range(3), repeat=len(ids))), dtype=int)
        conductance = G[local]
        d = 1 / (conductance @ (a*a))
        dc = d * (conductance @ (a*bias[ids]))
        drop = d * (B[local] @ a)
        unit = np.zeros(len(N))
        unit[ids] = a
        w = unit @ T
        embedding.append(unit)
        directions.append(w)
        blocks.append(dict(ids=ids, a=a.tolist(), w=w.tolist(),
                           d=d.tolist(), dc=dc.tolist(), drop=drop.tolist()))
    A, W = np.array(embedding).T, np.array(directions)
    if len(blocks) != N.shape[1] or np.max(abs(A @ W - T)) > tol:
        raise ValueError("cannot recover voltage-current projection")
    # In these local coordinates every column of nullspace is a linear current constraint.
    nullspace = np.linalg.svd(W.T, full_matrices=True)[2][2:].T
    return dict(ports=len(N), blocks=blocks, T=T.tolist(), bias=bias.tolist(),
                current_constraints=nullspace.tolist(), G=G.tolist(), B=B.tolist(),
                bounds=bounds.tolist(), h=h, R=R, c=math.cos(angle), s=math.sin(angle),
                ch=math.cos(angle/2), sh=math.sin(angle/2))


def _inputs(model, history):
    n = model["ports"]
    a = {k: np.asarray(history[k]) for k in ("g","gp","v","i","v2","i2","dc","dc2","vf")}
    if a["g"].ndim != 2 or n < 2:
        raise ValueError("expected a time-by-port gate array")
    rows = len(a["g"])
    for key, arr in a.items():
        width = 1 if key in ("dc","dc2","vf") else n
        if arr.dtype.kind not in "biuf" or arr.shape != (rows,width) or not np.isfinite(arr).all():
            raise ValueError(f"invalid shape or values for {key}")
        if key not in ("g", "gp"):
            a[key] = arr.astype(float, copy=False)
    for k in ("g","gp"):
        if not np.all((a[k] == 0) | (a[k] == 1)):
            raise ValueError("gate must be binary")
        a[k] = a[k].astype(np.int8, copy=False)
    if np.any(a["vf"] < 0) or rows == 0:
        raise ValueError("drop must be nonnegative and history nonempty")
    return a


def _state(s, shape):
    s = np.asarray(s)
    if s.shape != shape or not np.all((s == 0) | (s == 1) | (s == 2)):
        raise ValueError("invalid state values or shape")
    return s.astype(np.int8, copy=False)


def _prepare(m, a):
    dc, dc2, vf = a["dc"][:,0], a["dc2"][:,0], a["vf"][:,0]
    def mode(k):
        weights = [row[k] for row in m["T"]]
        def dot(x):
            return sum(v*a[x][:,j] for j,v in enumerate(weights))
        avg = sum(v*b for v,b in zip(weights,m["bias"]))
        return -dot("i"), -dot("i2"), dot("v")-avg*dc, dot("v2")-avg*dc2
    x, xp, u, up = mode(0)
    y, yp, v, vp = mode(1)
    low, high = m["bounds"]
    terms = [(b["ids"], b["a"], *b["w"], np.asarray(b["d"]),
              np.asarray(b["dc"]), np.asarray(b["drop"])) for b in m["blocks"]]
    return (x, xp, u, up, y, yp, v, vp, dc, vf, low*vf, high*vf, terms)


def _factors(m, prep, state, with_offset):
    """Sum independent local contributions to the three symmetric coefficients."""
    dc, vf, terms = prep[8], prep[9], prep[-1]
    h = m["h"]
    A = C = 1 + h*m["R"]
    D = f = g = 0.
    offsets = []
    for ids, alpha, r, s, d, cb, cd in terms:
        index = state[:,ids[0]].astype(np.int32)
        for j in ids[1:]:
            index = 3*index + state[:,j]
        inv = d[index]
        A = A + (h*r*r)*inv
        D = D + (h*r*s)*inv
        C = C + (h*s*s)*inv
        if with_offset:
            offset = cb[index]*dc + cd[index]*vf
            f = f - r*offset
            g = g - s*offset
            offsets.append((ids,alpha,r,s,inv,offset))
    return A, D, C, f, g, offsets


def _run(m, prep, a, previous, older, capture=False):
    x, xp, u, up, y, yp, v, vp, dc, vf, low, high, _ = prep
    A, D, C, _, _, _ = _factors(m, prep, previous, False)
    h, R, c, s, ch, sh = (m[k] for k in ("h","R","c","s","ch","sh"))
    switch = np.any(previous != older, axis=1)
    U, V = u-R*x, v-R*y
    bx = np.where(switch,(1+A)*U+D*V,U+up-R*xp) - (x-xp)/h
    by = np.where(switch,D*U+(1+C)*V,V+vp-R*yp) - (y-yp)/h
    p = np.where(switch,A+ch,1+c)
    q = np.where(switch,C+ch,1+c)
    r = np.where(switch,D+sh,s)
    t = np.where(switch,D-sh,-s)
    inv = 1/(p*q-r*t)
    ex = (q*bx-r*by)*inv
    ey = (p*by-t*bx)*inv
    xh, yh = x-h*(ch*ex-sh*ey), y-h*(sh*ex+ch*ey)
    xf, yf = -h*(c*ex-s*ey), -h*(s*ex+c*ey)
    gate = a["g"]
    state = np.where(gate != a["gp"], 2*gate, previous)
    trace = []
    for _ in range(2):
        A, D, C, f, g, offsets = _factors(m, prep, state, True)
        inv = 1/(A*C-D*D)
        b1, b2 = xh+h*f, yh+h*g
        mx, my = (C*b1-D*b2)*inv, (A*b2-D*b1)*inv
        b1, b2 = mx+xf+h*f, my+yf+h*g
        endx, endy = (C*b1-D*b2)*inv, (A*b2-D*b1)*inv
        if capture:
            volts = np.empty(state.shape, dtype=float)
        for ids, alpha, r, s, d, off in offsets:
            delta = off+d*(r*endx+s*endy)
            for j, weight in zip(ids,alpha):
                voltage = m["bias"][j]*dc-weight*delta
                state[:,j] = np.where(voltage<low,1,np.where((voltage>high)&(gate[:,j]==1),2,0))
                if capture:
                    volts[:,j] = voltage
        if capture:
            trace.append(volts)
    return (state,trace) if capture else state


def predict(model, history, previous, older, *, trace=False):
    """Predict one or many independent rows, optionally returning trial voltages."""
    a = _inputs(model,history)
    shape = a["g"].shape
    return _run(model,_prepare(model,a),a,_state(previous,shape),_state(older,shape),trace)


def feedback(model, history, initial, older, *, max_passes=None):
    """Predict a contiguous trace using two initial state vectors only.

    Parallel fixed-point updates of a strictly causal recurrence, equivalent to a
    forward loop at convergence. The optional pass limit fails explicitly.
    """
    a = _inputs(model,history)
    shape = (model["ports"],)
    first, second = _state(initial,shape), _state(older,shape)
    prep = _prepare(model,a)
    prev = np.zeros_like(a["g"])
    n = len(prev)
    for _ in range(n+1 if max_passes is None else min(n+1, max_passes)):
        one = np.vstack((first,prev[:-1]))
        two = np.vstack((second,one[:-1]))
        pred = _run(model,prep,a,one,two)
        if np.array_equal(pred,prev):
            return pred
        prev = pred
    raise RuntimeError("feedback did not converge within the requested pass limit")


# Only calibration uses SVD, FFT and nonlinear least squares.
RANK_TOL = 1e-8


def _basis(z):
    _, singular, rows = np.linalg.svd(z, full_matrices=False)
    return rows[singular > singular[0] * RANK_TOL].T, singular


def reconstruct_older(model, history):
    """Infer two-step-old states from analog records and trained branch laws."""
    a = _inputs(model, history)
    return _lag2(a, np.asarray(model["G"]), np.asarray(model["B"]))


def _lag2(a, conductance, offset):
    mismatch = abs(a["v2"][:, :, None] * conductance
                   + a["vf"][:, :, None] * offset - a["i2"][:, :, None])
    return np.argmin(mismatch, axis=2).astype(np.int8)


def _reduced(state, c):
    """Offline calibration values, assembled from the same rank-one factors."""
    N, Q = c["N"], c["Q"]
    T = N @ Q
    D = np.zeros((len(state), 2, 2))
    for ids, direction in _components(N @ N.T, RANK_TOL):
        w = direction @ T[ids]
        d = 1 / (c["G"][state[:, ids]] @ (direction**2))
        D += d[:, None, None] * np.outer(w, w)
    return D


def _rotation_frame(harmonic, independent):
    """Estimate rotation without cancelling equal and opposite phasors."""
    signals = harmonic if independent else [np.mean(harmonic, axis=0)]
    frames = []
    for h in signals:
        u, ss, vh = np.linalg.svd(np.column_stack([h.real, -h.imag]), full_matrices=False)
        if len(ss) < 2 or min(ss) <= max(ss)*RANK_TOL:
            raise ValueError("unidentified rotation")
        frames.append(u @ vh)
    if any(np.linalg.det(f @ frames[0].T) <= 0 for f in frames[1:]):
        raise ValueError("inconsistent rotation directions")
    # In two dimensions all orthogonal frames of the same handedness
    # produce the same rotation generator, irrespective of phase.
    return frames[0]


def _phase_columns(now, half, mirrored):
    """Fit independent excitation coefficients with common dynamics."""
    flag = np.asarray(mirrored, dtype=bool)
    if flag.shape != (len(now),) or not flag.any() or flag.all():
        raise ValueError("Both phase families need switching observations")
    def expand(x):
        return np.column_stack([x * (~flag[:, None]), x * flag[:, None]])
    return expand(now), expand(half)


def fit(history, state, time, groups, *, independent_rotation=False, mirrored=None):
    """Return (portable model, audit) fitted on training histories only.

    state is the observed PREVIOUS path for each port. Use at least one
    second per group and a synchronized, sufficiently excited initial 50 ms.
    No current target labels are accepted. See docs/coupled.md for assumptions.
    """
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise ImportError("Install scipy>=1.10 for coupled.fit") from exc

    state = np.asarray(state)
    if state.ndim != 2:
        raise ValueError("training state must have shape (rows, ports)")
    a = _inputs({"ports": state.shape[1]}, history)
    state = _state(state, a["g"].shape)
    time = np.asarray(time, dtype=float)
    groups = np.asarray(groups)
    if time.shape != (len(state),) or groups.shape != time.shape or not np.isfinite(time).all():
        raise ValueError("expected synchronized time and group vectors")
    if groups.dtype.kind not in "biufUS" or (groups.dtype.kind == "f" and not np.isfinite(groups).all()):
        raise ValueError("expected finite numeric or text group identifiers")
    ids = np.unique(groups)
    intervals = [np.diff(time[groups == k]) for k in ids]
    if any(not len(x) for x in intervals):
        raise ValueError("insufficient training lengths")
    dt = float(f"{np.median([np.median(x) for x in intervals]):.10g}")
    if dt <= 0 or dt > .05:
        raise ValueError("invalid timestep")
    aperture = round(1/dt)
    for x in intervals:
        if len(x)+1 < aperture or not np.allclose(x, dt, rtol=1e-6, atol=1e-13):
            raise ValueError("expected at least one second of regularly sampled training")

    # Fit the three affine port laws from previous records, shared by all ports.
    conductance, offset, errors = [], [], []
    for j in range(3):
        idx = state == j
        samples = np.column_stack([a["v"][idx], np.broadcast_to(a["vf"], state.shape)[idx]])
        vals = a["i"][idx]
        w, _, rank, _ = np.linalg.lstsq(samples, vals, rcond=None)
        if rank != 2:
            raise ValueError("unidentified branch law")
        conductance.append(w[0])
        offset.append(w[1])
        errors.append(float(np.max(abs(samples @ w - vals))))
    G, B = np.array(conductance), np.array(offset)
    if G[0] <= 0 or np.any(G[1:] <= G[0]):
        raise ValueError("invalid conductance ordering")

    # Remove the DC component and discover the active voltage/current spaces.
    mean = np.linalg.lstsq(a["v"], a["dc"][:, 0], rcond=RANK_TOL)[0]
    if not (mean @ mean > 0):
        raise ValueError("unidentified DC component")
    bias = mean / (mean @ mean)
    residual = a["v"] - a["dc"] * bias
    N, sv = _basis(residual)
    if N.shape[1] < 2:
        raise ValueError("insufficient voltage rank")
    Q, si = _basis(-a["i"] @ N)
    if Q.shape[1] != 2:
        raise ValueError("expected two current modes")
    T = N @ Q
    c = dict(G=G, B=B, bias=bias, N=N, Q=Q, dt=dt)
    q, q2, z = -a["i"] @ T, -a["i2"] @ T, residual @ T

    # Estimate the fundamental rotation plane and direction.
    frequencies, harmonic = [], []
    for k in ids:
        sig = q[groups == k][:aperture]
        spectrum = np.fft.rfft(sig - sig.mean(axis=0), axis=0)
        j = 1 + np.argmax(np.linalg.norm(spectrum[1:], axis=1))
        frequencies.append(np.fft.rfftfreq(len(sig), dt)[j])
        harmonic.append(spectrum[j])
    freq = float(np.median(frequencies))
    omega = 2*np.pi*freq*dt
    F = _rotation_frame(harmonic, independent_rotation)
    J = F @ np.array([[0., -1.], [1., 0.]]) @ F.T
    c.update(frequency=freq, J=J, plane=F @ F.T)

    # Fit h and R at switched samples from the initial 50 ms of training.
    tc = time - dt
    if any(abs(tc[groups == k][0]) >= .05 for k in ids):
        raise ValueError("expected times relative to a synchronized start")
    idx = (np.rint(tc/dt) < round(.05/dt)) & (state != _lag2(a, G, B)).any(axis=1)
    D = _reduced(state[idx], c)
    q, z = q[idx], z[idx]
    target = q - q2[idx]
    theta = 2*np.pi*freq*tc[idx]
    now = np.column_stack([np.cos(theta), np.sin(theta)])
    half = np.column_stack([np.cos(theta-omega/2), np.sin(theta-omega/2)])
    if mirrored is not None:
        mirrored = np.asarray(mirrored)
        if (mirrored.shape != groups.shape or mirrored.dtype.kind != 'b'
                or any(np.unique(mirrored[groups == k]).size != 1 for k in ids)):
            raise ValueError("Expected a consistent phase family per trajectory")
        now, half = _phase_columns(now, half, mirrored[idx])
    m = q.shape[1]
    if len(q) <= now.shape[1]*m+2:
        raise ValueError("insufficient switching observations")
    design = np.column_stack([z.ravel(), q.ravel(), np.kron(now, np.eye(m))])
    w = np.linalg.lstsq(design, target.ravel(), rcond=None)[0]
    if w[0] <= 0:
        raise ValueError("invalid initial time coefficient")
    init = np.r_[w[0]/2, abs(w[1]/w[0]), -w[2:]/w[0]]

    def objective(params):
        h, damping = params[:2]
        coef = params[2:].reshape(now.shape[1], m)
        delta = h*(z - now @ coef - damping*q)
        shift = np.matmul(D, delta[..., None])[..., 0]
        return (delta + h*(z + shift - half @ coef - damping*(q-delta)) - target).ravel()

    low = np.r_[1e-12, 0., np.full(now.shape[1]*m, -np.inf)]
    opt = least_squares(lambda x: 1e6*objective(x), init, bounds=(low, np.inf), x_scale="jac")
    if not opt.success or np.linalg.matrix_rank(opt.jac) != len(init):
        raise ValueError("unidentified dynamics")
    c.update(h=opt.x[0], R=opt.x[1])
    audit = dict(
        groups=ids.tolist(), count=len(state), calibration_count=len(q),
        modal_L=float(dt/(2*opt.x[0])),
        calibration_rms=float(np.sqrt(np.mean(objective(opt.x)**2))),
        branch_abs_error=errors, voltage_singular_values=sv.tolist(),
        current_singular_values=si.tolist(), voltage_rank=int(N.shape[1]),
        current_rank=int(Q.shape[1]), frequency_bins=[float(f) for f in frequencies],
        voltage_projection_max=float(np.max(abs(residual - residual @ N @ N.T))),
        current_projection_max=float(np.max(abs(a["i"] @ N - a["i"] @ T @ Q.T))),
        calibrated_parameters={k: v.tolist() if isinstance(v, np.ndarray) else float(v)
                               for k, v in c.items()},
    )
    if independent_rotation:
        audit['rotation_groups'] = len(harmonic)
        audit['excitation_families'] = now.shape[1] // 2
        audit['harmonic_ratio'] = float(np.linalg.norm(np.mean(harmonic, axis=0)) /
                                        np.mean(np.linalg.norm(harmonic, axis=1)))
    return compile_model(c), audit


def make_step(model):
    """Build a scalar causal kernel with prebound float coefficients.

    step(g, gp, v, i, v2, i2, dc, dc2, vf, previous, older) -> state tuple.
    Arguments are flat port sequences and three scalar amplitudes. Use built-in
    integers and floats. The returned function checks inputs before calculation.
    """
    n = model["ports"]
    h, R, c, s, ch, sh = (model[k] for k in ("h","R","c","s","ch","sh"))
    bias = model["bias"]
    T = model["T"]
    low, high = model["bounds"]
    blocks = [(b["ids"], b["a"], *b["w"], b["d"], b["dc"], b["drop"])
              for b in model["blocks"]]
    def step(g, gp, v, i, v2, i2, dc, dc2, vf, previous, older):
        fields = (g, gp, v, i, v2, i2, previous, older)
        if any(len(seq) != n for seq in fields):
            raise ValueError("incorrect port count")
        if any(z not in (0, 1) for seq in (g, gp) for z in seq):
            raise ValueError("expected binary gates")
        if any(z not in (0, 1, 2) for seq in (previous, older) for z in seq):
            raise ValueError("expected state codes 0, 1, 2")
        if vf < 0 or any(not math.isfinite(z) for seq in (v, i, v2, i2, (dc, dc2, vf)) for z in seq):
            raise ValueError("invalid history values")
        x = y = xp = yp = U = V = Up = Vp = 0.
        for j,(a,b) in enumerate(T):
            u = v[j]-dc*bias[j]
            up = v2[j]-dc2*bias[j]
            U += a*u
            V += b*u
            Up += a*up
            Vp += b*up
            x -= a*i[j]
            y -= b*i[j]
            xp -= a*i2[j]
            yp -= b*i2[j]
        U -= R*x
        V -= R*y
        if any(u != v for u,v in zip(previous,older)):
            A = C = 1+h*R
            D = 0.
            for ids,_,r,t,table,_,_ in blocks:
                index = 0
                for j in ids:
                    index = index*3 + int(previous[j])
                d = h*table[index]
                A += d*r*r
                D += d*r*t
                C += d*t*t
            bx = (1+A)*U+D*V
            by = D*U+(1+C)*V
            P, Q, L, M = A+ch, C+ch, D+sh, D-sh
        else:
            bx, by = U+Up-R*xp, V+Vp-R*yp
            P, Q, L, M = 1+c, 1+c, s, -s
        bx -= (x-xp)/h
        by -= (y-yp)/h
        inv = 1/(P*Q-L*M)
        ex, ey = (Q*bx-L*by)*inv, (P*by-M*bx)*inv
        xh, yh = x-h*(ch*ex-sh*ey), y-h*(sh*ex+ch*ey)
        xf, yf = -h*(c*ex-s*ey), -h*(s*ex+c*ey)
        z = [2*g[j] if g[j]!=gp[j] else previous[j] for j in range(n)]
        lo, hi = low*vf, high*vf
        for _ in range(2):
            A = C = 1+h*R
            D = f1 = f2 = 0.
            factors = []
            for ids,alpha,r,t,table,db,df in blocks:
                index = 0
                for j in ids:
                    index = index*3 + int(z[j])
                d = table[index]
                off = db[index]*dc + df[index]*vf
                A += h*d*r*r
                D += h*d*r*t
                C += h*d*t*t
                f1 -= h*r*off
                f2 -= h*t*off
                factors.append((ids,alpha,r,t,d,off))
            inv = 1/(A*C-D*D)
            p, q = xh+f1, yh+f2
            mx, my = (C*p-D*q)*inv, (A*q-D*p)*inv
            p, q = mx+xf+f1, my+yf+f2
            endx, endy = (C*p-D*q)*inv, (A*q-D*p)*inv
            for ids,alpha,r,t,d,off in factors:
                correction = off+d*(r*endx+t*endy)
                for j,a in zip(ids,alpha):
                    voltage = bias[j]*dc-a*correction
                    z[j] = 1 if voltage<lo else 2 if g[j] and voltage>hi else 0
        return tuple(z)
    return step
