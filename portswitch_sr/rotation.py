"""Offline calibration using one cycle of completed electrical histories at a time.

Training only. The fitted h is an optimizer starting point. Other coefficients
remain fixed. No current target labels, evaluation traces or device-specific
rules enter this calculation. See docs/rotation.md for the assumptions.
"""
from copy import deepcopy

import numpy as np

from . import coupled

__all__ = ["recalibrate"]


def _validate_model(model):
    """Check the subset of a compiled coupled model used by the estimator."""
    n = model["ports"]
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("expected at least two ports")
    for key in ("h", "R", "c", "s", "ch", "sh"):
        if isinstance(model[key], bool) or not np.isscalar(model[key]) or not np.isfinite(model[key]):
            raise ValueError("invalid scalar coefficient")
    if model["h"] <= 0 or model["R"] < 0:
        raise ValueError("expected positive h and nonnegative damping")
    angle = np.arctan2(model["s"], model["c"])
    if not 0 < abs(angle) < np.pi:
        raise ValueError("invalid rotation")
    expected = [np.cos(angle), np.sin(angle), np.cos(angle/2), np.sin(angle/2)]
    actual = [model[k] for k in ("c", "s", "ch", "sh")]
    if not np.allclose(actual, expected, atol=1e-8, rtol=0):
        raise ValueError("inconsistent full- and half-step rotation")
    for key, shape in (("T", (n, 2)), ("bias", (n,)), ("G", (3,)), ("B", (3,))):
        x = np.asarray(model[key])
        if x.shape != shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            raise ValueError("invalid modal coordinates or branch coefficients")
    T = np.asarray(model["T"])
    if not np.allclose(T.T @ T, np.eye(2), atol=1e-8, rtol=0):
        raise ValueError("expected two orthonormal current modes")
    seen = []
    for block in model["blocks"]:
        ids = np.asarray(block["ids"])
        if (ids.ndim != 1 or not 1 <= len(ids) <= 8 or ids.dtype.kind not in "iu"
                or np.any(ids < 0) or np.any(ids >= n)):
            raise ValueError("invalid voltage support")
        seen.extend(ids.tolist())
        w = np.asarray(block["w"], dtype=float)
        d = np.asarray(block["d"], dtype=float)
        if (w.shape != (2,) or d.shape != (3**len(ids),) or not np.isfinite(w).all()
                or not np.isfinite(d).all() or np.any(d <= 0)):
            raise ValueError("invalid local conductance factors")
    if sorted(seen) != list(range(n)):
        raise ValueError("expected voltage supports to partition all ports")


def _prepare(model, history, state, groups):
    """Build independent complete, nonoverlapping windows inside each group."""
    group = np.asarray(groups)
    history = coupled._inputs(model, history)
    state = coupled._state(state, history["g"].shape)
    older = coupled.reconstruct_older(model, history)
    if group.dtype.kind not in "iufUS" or (group.dtype.kind == "f" and not np.isfinite(group).all()):
        raise ValueError("expected finite numeric or text group identifiers")
    if state.shape != older.shape or group.shape != (len(state),):
        raise ValueError("expected aligned groups and previous states")
    angle = np.arctan2(model["s"], model["c"])
    if not 0 < abs(angle) < np.pi:
        raise ValueError("invalid rotation")
    length = int(round(2*np.pi/abs(angle)))
    if length < 4:
        raise ValueError("fewer than four samples per fundamental cycle")
    ids, indexes, discarded = [], [], []
    for value in np.unique(group):
        pos = np.flatnonzero(group == value)
        if len(pos) < length or np.any(np.diff(pos)!=1):
            raise ValueError("need one or more complete contiguous cycles per group")
        for prev, lag in (("v", "v2"), ("i", "i2"), ("dc", "dc2")):
            if not np.allclose(history[prev][pos[:-1]], history[lag][pos[1:]], atol=1e-12, rtol=1e-10):
                raise ValueError("noncontiguous electrical histories")
        if not np.array_equal(state[pos[:-1]], older[pos[1:]]):
            raise ValueError("lag alignment or branch reconstruction mismatch")
        count = len(pos)//length
        ids.extend([value]*count)
        indexes.append(pos[:count*length].reshape(count,length))
        discarded.append(len(pos)-count*length)
    ix = np.concatenate(indexes)
    T = np.asarray(model["T"])
    bias = np.asarray(model["bias"])
    R = float(model["R"])
    def modal(v,i,dc):
        q = -history[i][ix] @ T
        z = (history[v][ix]-history[dc][ix]*bias) @ T
        return q,z-R*q
    q,u = modal("v","i","dc")
    qp,up = modal("v2","i2","dc2")
    change = np.any(state[ix]!=older[ix],axis=-1)
    # M = R I + sum_j d_j w_j w_j^T, only needed on switched rows.
    a = c = R
    b = 0.
    for block in model["blocks"]:
        code = np.zeros_like(ix)
        for j in block["ids"]:
            code = 3*code + state[ix,j].astype(int)
        d = np.asarray(block["d"])[code]
        r,s = block["w"]
        a = a + r*r*d
        b = b + r*s*d
        c = c + s*s*d
    A,B,C = a*change,b*change,c*change
    # L = I + F^{-1} on unchanged rows, I + h M + F^{-1/2} otherwise.
    cosine = 1+np.where(change,model["ch"],model["c"])
    sine = np.where(change,model["sh"],model["s"])
    base = np.where(change[...,None],2*u,u+up)
    diff = q-qp
    return dict(window_group=np.asarray(ids), indexes=ix, discarded=discarded,
                switched=change.sum(axis=1), length=length,
                u=u, base=base, delta=diff, A=A, B=B, C=C, cosine=cosine, sine=sine,
                c=model["c"], s=model["s"])


def _residual(data, h):
    """Adjacent source rotation residual and its exact log-h derivative."""
    h = np.asarray(h)[:,None]
    delta = data["delta"]/h[...,None]
    U = data["u"]
    a,b,c = h*data["A"],h*data["B"],h*data["C"]
    p,t = data["cosine"]+a,data["cosine"]+c
    r,s = b+data["sine"],b-data["sine"]
    inv = 1/(p*t-r*s)
    def apply(x,y):
        return a*x+b*y,b*x+c*y
    def solve(x,y):
        return (t*x-r*y)*inv,(p*y-s*x)*inv
    dx,dy = apply(U[...,0],U[...,1])
    base = data["base"]-delta
    x,y = solve(base[...,0]+dx,base[...,1]+dy)
    dx,dy = apply(U[...,0]-x,U[...,1]-y)
    jx,jy = solve(dx+delta[...,0],dy+delta[...,1])
    def mismatch(x,y):
        c,s = data["c"],data["s"]
        return np.stack((x[:,1:] - c*x[:,:-1] + s*y[:,:-1],
                         y[:,1:] - s*x[:,:-1] - c*y[:,:-1]),axis=-1)
    return mismatch(x,y),mismatch(jx,jy)


def _estimate(data, initial):
    """Five bounded Gauss-Newton steps in log h for every complete cycle."""
    h = np.full(len(data["window_group"]), initial, dtype=float)
    for iteration in range(6):
        error, jac = _residual(data, h)
        rmse = np.sqrt(np.mean(error**2, axis=(1, 2)))
        strength = np.sum(jac*jac, axis=(1, 2))
        if np.any(strength <= 0) or not np.all(np.isfinite(strength)):
            raise ValueError("unidentified adjacent source dynamics")
        step = -(error*jac).sum((1, 2))/strength
        if iteration == 0:
            initial_rmse = rmse
        if iteration < 5:
            h *= np.exp(np.clip(step, -np.log(2.), np.log(2.)))
    if not all(np.isfinite(x).all() for x in (h, initial_rmse, rmse, step)) or np.any(h <= 0):
        raise ValueError("nonfinite window calibration")
    if np.max(np.abs(step)) > 1e-6:
        raise ValueError("source-consistency calibration did not converge in every window")
    return h, initial_rmse, rmse, step


def _describe(values):
    center = float(np.median(values))
    return dict(minimum=float(np.min(values)), p10=float(np.quantile(values, .1)),
                median=center, p90=float(np.quantile(values, .9)), maximum=float(np.max(values)),
                mad=float(np.median(abs(values-center))))


def recalibrate(model, history, previous, groups):
    """Re-estimate h on completed training histories and return (copy, audit).

    Use a trusted compiled coupled model, aligned historical paths and contiguous
    group identifiers. Each group must contain at least one full cycle at the
    fitted fundamental frequency. The calibrated value is the median of the
    per-group window medians. Empirical ranges do not provide coverage guarantees.
    Invalid inputs, unidentifiable windows and nonconvergence raise ValueError.
    """
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            _validate_model(model)
            data = _prepare(model, history, previous, groups)
            h, before, after, step = _estimate(data, float(model["h"]))
            ids = np.unique(data["window_group"])
            records = []
            for j, label in enumerate(ids):
                mask = data["window_group"] == label
                records.append(dict(
                    group=label.item(), windows=int(mask.sum()), discarded_tail=int(data["discarded"][j]),
                    switched_rows=int(data["switched"][mask].sum()), h=_describe(h[mask]),
                    window_h=h[mask].tolist(), source_rmse_before=_describe(before[mask]),
                    source_rmse_after=_describe(after[mask])))
            centers = np.array([r["h"]["median"] for r in records])
            result = deepcopy(model)
            result["h"] = float(np.median(centers))
            audit = dict(
                initial_h=float(model["h"]), calibrated_h=result["h"],
                window_length=int(data["length"]), window_count=len(h), groups=records,
                group_medians=_describe(centers), window_h=_describe(h),
                source_rmse_before=_describe(before), source_rmse_after=_describe(after),
                terminal_log_step_max=float(np.max(abs(step))),
                aggregation="median of group medians", updates=5,
                note="Empirical training-window variation only. No independent interval.")
            return result, audit
    except (KeyError, IndexError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError("invalid model, history or numerical calibration") from exc
