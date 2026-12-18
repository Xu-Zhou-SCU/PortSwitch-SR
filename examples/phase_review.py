"""Experimental one-step diagnostic for calibrated three-line bridges.

A two-cycle alone cannot justify changing a switch state. Check measured
rounding cells, conservation, modal direction and both reconstructed votes.
The projection and second pass are offline work outside the default kernel.
"""

import re
from itertools import combinations, product
from types import SimpleNamespace

import numpy as np
from portswitch_sr.audit import _group_rows
from portswitch_sr.coupled import compile_model
from portswitch_sr.history_storage import FAMILIES, pack_history, unpack_history
from portswitch_sr.physics import evaluate, predict


def bins(q):
    h = q.astype(np.float16)
    l = np.nextafter(h, np.float16(-np.inf)).astype(float)
    r = np.nextafter(h, np.float16(np.inf)).astype(float)
    lo = 0.5 * (l + q)
    hi = 0.5 * (r + q)
    lo = np.where((q == 0) & ~np.signbit(q), 0.0, lo)
    hi = np.where((q == 0) & np.signbit(q), -0.0, hi)
    return lo, hi


def branch_info(d, x, block):
    _l, i, v, _u = block
    z = x[:, d.vf, None]
    il, ih = bins(x[:, i])
    vl, vh = bins(x[:, v])
    hit = (vl[..., None] * d.g + d.b * z[..., None] <= ih[..., None]) & (
        vh[..., None] * d.g + d.b * z[..., None] >= il[..., None]
    )
    valid = (hit.sum(axis=2) == 1).all(axis=1)
    state = hit.argmax(axis=2)
    g = d.g[state]
    b = d.b[state] * z
    return valid, state, g, b


def mapping(d, x, block, g, b):
    # z = (Udc, L1, L2, L3). C z + d maps 4 primary variables
    # to all redundant observations, in pair order.
    n = len(x)
    C = np.zeros((n, 16, 4))
    offset = np.zeros((n, 16))
    C[:, :4, :] = np.eye(4)[None, :, :]
    for j in range(3):
        a = 2 * j
        h = a + 1
        denom = g[:, a] + g[:, h]
        for p, q, sign in [(a, h, 1.0), (h, a, -1.0)]:
            C[:, 10 + p, 0] = g[:, q] / denom
            C[:, 10 + p, j + 1] = sign / denom
            offset[:, 10 + p] = (b[:, q] - b[:, p]) / denom
            C[:, 4 + p] = g[:, p, None] * C[:, 10 + p]
            offset[:, 4 + p] = g[:, p] * offset[:, 10 + p] + b[:, p]
    return C, offset


def target(q, model, halfstep):
    # Correction in weighted least squares geometry, zero total line current.
    # Return 3 free variables packed as U, L1, L2; L3 is determined by KCL.
    z = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, -1.0]])
    H, c = model
    scale = 1.0 / halfstep
    A = (H @ z) * scale[:, :, None]
    right = (q - c) * scale
    # Equilibrate the three columns before small linear solves.
    norm = np.sqrt((A * A).sum(axis=1))
    A = A / norm[:, None, :]
    lhs = A.swapaxes(1, 2) @ A
    rhs = A.swapaxes(1, 2) @ right[:, :, None]
    p = np.linalg.solve(lhs, rhs)[:, :, 0] / norm
    return p @ z.T


def pack(d, x, block):
    l, i, v, u = block
    ids = [u] + l + i + v
    return x[:, ids], ids


def project(d, x, block, method="weighted"):
    flag, _st, g, b = branch_info(d, x, block)
    q, ids = pack(d, x, block)
    lo, hi = bins(q)
    C, a = mapping(d, x, block, g, b)
    sigma = (hi - lo) * 0.5
    if method == "flat":
        z = target(q, (C, a), np.ones_like(sigma))
    elif method == "line":
        z = q[:, :4].copy()
    elif method == "balanced":
        z = q[:, :4].copy()
        weights = sigma[:, 1:4] ** 2
        z[:, 1:] -= (
            z[:, 1:].sum(axis=1, keepdims=True)
            * weights
            / weights.sum(axis=1, keepdims=True)
        )
    elif method in ("weighted", "midpoint"):
        z = target(0.5 * (lo + hi) if method == "midpoint" else q, (C, a), sigma)
    else:
        raise ValueError(method)
    reconstructed = (C @ z[:, :, None])[:, :, 0] + a
    same = (
        reconstructed.astype(np.float16).view(np.uint16)
        == q.astype(np.float16).view(np.uint16)
    ).all(axis=1)
    inside = ((reconstructed >= lo) & (reconstructed <= hi)).all(axis=1)
    return ids, reconstructed, flag, same, inside


def reconstructed(d, q, method, guard="stable", lags=2):
    a = q.copy()
    validity = []
    for block in d.blocks[:lags]:
        ids, p, flag, same, inside = project(d, q, block, method)
        ok = flag & same if guard == "roundtrip" else flag
        a[:, ids] = np.where(ok[:, None], p, q[:, ids])
        validity.append(
            {
                "eligible": int(ok.sum()),
                "unique": int(flag.sum()),
                "roundtrip": int(same.sum()),
                "inside": int(inside.sum()),
            }
        )
    return a, validity


# Any basis for the three-dimensional subspace gives the same unique minimizer.
R = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, -1.0]])
FACES = [
    (
        np.array(list(combinations(range(16), k))),
        np.array(list(product([False, True], repeat=k))),
    )
    for k in (1, 2, 3)
]


def one(q, C, a, lo, hi):
    # A strictly interior shrunken interval keeps ties and signed zero unambiguous.
    # Reject ambiguous states and empty domains at the caller.
    sigma = (hi - lo) / 2
    anchor = np.array([q[0], q[1], q[2]])
    M = C @ R
    residual = (M @ anchor + a - q) / sigma
    Q, T = np.linalg.qr(M / sigma[:, None], mode="reduced")
    p = -Q.T @ residual
    initial = Q @ p + residual
    low = (lo - q) / sigma - initial + 1.0e-6
    high = (hi - q) / sigma - initial - 1.0e-6
    options = []
    if np.all(low <= 0.0) and np.all(high >= 0.0):
        options = [np.zeros((1, 3))]
    else:
        for idx, mask in FACES:
            A = Q[idx]
            b = np.where(mask[None, :, :], high[idx][:, None, :], low[idx][:, None, :])
            # Project the origin onto each face, edge or vertex. Pseudoinverses
            # over dependent rows can propose extra feasible points only.
            y = b @ np.linalg.pinv(A, rcond=1.0e-12).swapaxes(1, 2)
            y = y.reshape(-1, 3)
            fitted = y @ Q.T
            ok = np.all((fitted >= low - 1.0e-9) & (fitted <= high + 1.0e-9), axis=1)
            if np.any(ok):
                options.append(y[ok])
    if not options:
        return None
    options = np.vstack(options)
    best = options[np.argmin(np.sum(options**2, axis=1))]
    z = anchor + np.linalg.solve(T, p + best)
    pred = M @ z + a
    if not np.array_equal(
        pred.astype(np.float16).view(np.uint16), q.astype(np.float16).view(np.uint16)
    ):
        return None
    return pred


def source(d, x, lag=0):
    """Infer the two-dimensional source using only successive completed histories."""
    T = np.array(d.cal["N"]) @ np.array(d.cal["Q"])
    h = d.cal["h"]
    R = d.cal["R"]
    bias = np.array(d.cal["bias"])
    theta = np.sign(d.cal["J"][1][0]) * 2 * np.pi * d.cal["dt"] * d.cal["frequency"]

    def observation(block):
        _l, i, v, u = block
        order = np.argsort(d.pairs.ravel())
        branch = x[:, i][:, order]
        voltage = x[:, v][:, order]
        s = np.argmin(
            abs(
                voltage[..., None] * d.g
                + x[:, d.vf, None, None] * d.b
                - branch[..., None]
            ),
            axis=2,
        )
        return -branch @ T, (voltage - x[:, u, None] * bias) @ T, s

    p, u, s = observation(d.blocks[lag])
    pp, up, sp = observation(d.blocks[lag + 1])
    switch = (s != sp).any(axis=1)
    A = (1 + h * R) * np.broadcast_to(np.eye(2), (len(x), 2, 2))
    for a, b in d.pairs:
        axis = T[a] - T[b]
        A += (
            h
            * np.outer(axis, axis)[None, :, :]
            / (d.g[s[:, a]] + d.g[s[:, b]])[:, None, None]
        )
    I = np.eye(2)
    C = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    H = np.array(
        [
            [np.cos(theta / 2), np.sin(theta / 2)],
            [-np.sin(theta / 2), np.cos(theta / 2)],
        ]
    )
    M = np.where(switch[:, None, None], A + H, I + C)
    v = u - R * p
    rhs = (
        np.where(switch[:, None], ((I + A) @ v[:, :, None])[:, :, 0], v + up - R * pp)
        - (p - pp) / h
    )
    return np.linalg.solve(M, rhs[:, :, None])[:, :, 0], switch


def mismatch(d, x, reverse=False):
    """Compare successive inferred sources under a signed one-step advance.

    Both source solves always use the calibrated full- and half-step angles.
    reverse=True only reverses the final advance of the older row vector.
    It does not permute phases or recalibrate a reversed physical system.
    """
    t = (
        np.sign(d.cal["J"][1][0])
        * 2
        * np.pi
        * d.cal["dt"]
        * d.cal["frequency"]
        * (-1 if reverse else 1)
    )
    J = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    a, w = source(d, x, 0)
    b, v = source(d, x, 1)
    return np.linalg.norm(a - b @ J, axis=1), a, w, v


def _check_calibration(cal, pairs):
    """Validate the two-mode calibration and the pair identities used by mapping."""
    shapes = {
        "G": (3,), "B": (3,), "bias": (6,), "N": (6, 3), "Q": (3, 2),
        "J": (2, 2), "plane": (2, 2), "dt": (), "frequency": (), "h": (), "R": (),
    }
    if not isinstance(cal, dict):
        raise ValueError("Expected a calibration dictionary")
    for key, shape in shapes.items():
        value = np.asarray(cal.get(key))
        if value.shape != shape or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
            raise ValueError(f"Invalid calibration field: {key}")
    # Reuse the compiler's orthonormality, branch, damping and rotation checks.
    compiled = compile_model(cal)
    basis = np.asarray(cal["N"])[pairs]
    bias = np.asarray(cal["bias"])[pairs]
    axes = np.asarray(compiled["T"])[pairs]
    if (
        not np.allclose(basis.sum(axis=1), 0, rtol=0, atol=1e-8)
        or not np.allclose(bias.sum(axis=1), 1, rtol=0, atol=1e-8)
        or not np.allclose((axes[:, 0] - axes[:, 1]).sum(axis=0), 0, rtol=0, atol=1e-8)
    ):
        raise ValueError("Line pairs or current directions disagree with the calibration")


def _check_step(time, group, dt):
    """Independent trajectories may have different starting times."""
    if time is None:
        return
    for _, rows in _group_rows(group, len(time)):
        increments = np.diff(time[rows])
        if np.any(increments <= 0) or not np.allclose(increments, dt, rtol=1e-6, atol=1e-13):
            raise ValueError("Within-group time step differs from the calibration")


def profile(names, channels, cal):
    names = list(names)
    channels = list(channels)
    lines = [k[:-5] for k in names if re.fullmatch(r"io\d\d_prev", k)]
    pairs = np.array([[int(x) - 1 for x in line[2:]] for line in lines])
    if (
        len(lines) != 3
        or len(channels) != 2 * len(lines)
        or sorted(pairs.ravel()) != list(range(len(channels)))
        or channels != ["S" + str(i + 1) for i in range(len(channels))]
    ):
        raise ValueError("Required balanced paired three-line geometry is absent")
    blocks = []
    for suffix in ("_prev", "_prev2", "_prev3"):
        blocks.append(
            (
                [names.index(line + suffix) for line in lines],
                [names.index("ice" + str(i + 1) + suffix) for i in pairs.ravel()],
                [names.index("vce" + str(i + 1) + suffix) for i in pairs.ravel()],
                names.index("udc" + suffix),
            )
        )
    if len(set(names)) != len(names):
        raise ValueError("Duplicate input names")
    _check_calibration(cal, pairs)
    G, B = np.array(cal["G"]), np.array(cal["B"])
    gates = [names.index("G" + c[1:]) for c in channels]
    gates.extend(i for i, name in enumerate(names) if re.fullmatch(r"G[1-6]_prev\d*", name))
    return SimpleNamespace(
        names=names,
        channels=channels,
        blocks=blocks,
        pairs=pairs,
        g=G,
        b=B,
        cal=cal,
        slots=[names.index(c.lower() + "_prev") for c in channels],
        gates=gates,
        vf=names.index("vfvd"),
    )


def gate(states):
    if states.ndim != 3:
        raise ValueError("Trial order must be row, stage, role")
    if states.shape[1] < 4:
        return np.zeros((len(states), states.shape[-1]), bool)
    a, b, c, d = states[:, -4:].transpose(1, 0, 2)
    return (a == c) & (b == d) & (a != b) & (d == 0)


def reconsider(d, x, states, evaluate):
    """Retain the original decision on failed prerequisites or disagreement."""
    y = states[:, -1].astype(np.int8, copy=True)
    mask = gate(states)
    chosen = np.flatnonzero(mask.any(axis=1))
    diagnostics = []
    if not len(chosen):
        return y, diagnostics
    # The estimate must re-encode to the same full observation at all lags.
    # The unconstrained line-only estimate is a separate corroborating vote.
    for k in chosen:
        q = x[k : k + 1]
        ids = [j for l, i, v, u in d.blocks for j in l + i + v + [u]]
        if (
            not np.isfinite(q).all()
            or np.any(abs(q[:, ids]) >= 65504.0)
            or not np.array_equal(q[:, ids].astype(np.float16), q[:, ids])
        ):
            continue
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                z = q.copy()
                for lag, block in enumerate(d.blocks):
                    valid, states0, g, b = branch_info(d, q, block)
                    if not valid[0]:
                        break
                    if lag == 0 and not np.array_equal(
                        states0[0, np.argsort(d.pairs.ravel())], q[0, d.slots]
                    ):
                        break
                    obs, indices = pack(d, q, block)
                    lo, hi = bins(obs)
                    matrix, offset = mapping(d, q, block, g, b)
                    est = one(obs[0], matrix[0], offset[0], lo[0], hi[0])
                    if est is None:
                        break
                    z[0, indices] = est
                else:
                    if not np.array_equal(
                        z[:, ids].astype(np.float16).view(np.uint16),
                        q[:, ids].astype(np.float16).view(np.uint16),
                    ):
                        continue
                    balance, _ = reconstructed(d, q, "balanced")
                    rp = float(mismatch(d, z)[0][0])
                    rh = float(mismatch(d, q)[0][0])
                    reverse = float(mismatch(d, z, True)[0][0])
                    if not np.isfinite([rp, rh, reverse]).all():
                        continue
                    v = evaluate(np.vstack([balance, z]))
                    keep = (
                        mask[k]
                        & (v[0] == v[1])
                        & (v[1] > 0)
                        & (rp < rh)
                        & (rp < reverse)
                    )
                    y[k, keep] = v[1, keep]
                    diagnostics.append(
                        {
                            "local": int(k),
                            "raw": rh,
                            "projected": rp,
                            "reversed": reverse,
                            "triggered": int(mask[k].sum()),
                            "accepted": int(keep.sum()),
                        }
                    )
            except (np.linalg.LinAlgError, FloatingPointError, ArithmeticError):
                continue
    return y, diagnostics


def _stages(model):
    """Read stage outputs of an unfactored synchronous coupled graph."""
    names = model["inputs"]
    outputs = model["channels"]
    defs = dict(model.get("bindings", ()))
    by_gate = {f"G{i + 1}": [] for i in range(len(outputs))}
    for key, expr in defs.items():
        if (
            not isinstance(expr, (tuple, list))
            or expr[0] != "where"
            or expr[2] != 1
            or not isinstance(expr[3], str)
        ):
            continue
        other = defs.get(expr[3])
        if (
            not isinstance(other, (tuple, list))
            or other[0] != "where"
            or other[3] != 0
            or not isinstance(other[2], str)
        ):
            continue
        drive = defs.get(other[2])
        if not isinstance(drive, (tuple, list)) or drive[0] != "mul" or drive[2] != 2:
            continue
        if isinstance(drive[1], str) and drive[1] in by_gate:
            by_gate[drive[1]].append(key)
    count = model.get("stages")
    if (
        type(count) is not int
        or count < 4
        or any(len(x) != count for x in by_gate.values())
        or [v[-1] for v in by_gate.values()] != list(model["rules"])
    ):
        raise ValueError("Expected the original coupled graph with its trial bindings")
    keys = [key for stage in zip(*by_gate.values()) for key in stage]

    def trial(x):
        scope = dict(zip(names, x.T))
        for key, expr in model["bindings"]:
            scope[key] = evaluate(expr, scope)
        stages = np.stack([np.broadcast_to(scope[k], len(x)) for k in keys], axis=1)
        if not np.isin(stages, [0.0, 1.0, 2.0]).all():
            raise ValueError("Unexpected trial codes")
        return stages.astype(np.int8).reshape(len(x), count, len(outputs))

    return trial


def review(model, calibration, histories, *, project_first=True):
    """Review a batch of one-step decisions on binary16 electrical histories.

    Supply the original unfactored graph with synchronous trial bindings.
    For state feedback the caller must pass the last accepted state in
    every memory slot. Never inject true states into an ongoing rollout.
    Gates, drop and previous state are supplied separately from measured
    electrical values, as columns of the same binary64 matrix.
    """
    x = np.asarray(histories)
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] != len(model["inputs"])
        or x.dtype != np.float64
        or np.ma.is_masked(histories)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a finite binary64 input matrix")
    d = profile(model["inputs"], model["channels"], calibration)
    ids = [j for l, i, v, u in d.blocks for j in l + i + v + [u]]
    if np.any(abs(x[:, ids]) >= 65504.0) or not np.array_equal(
        x[:, ids], x[:, ids].astype(np.float16)
    ):
        raise ValueError(
            "Use only finite, previously rounded binary16 electrical fields away from overflow"
        )
    if (
        not np.isin(x[:, d.gates], [0, 1]).all()
        or not np.isin(x[:, d.slots], [0, 1, 2]).all()
        or np.any(x[:, d.vf] < 0)
    ):
        raise ValueError("Invalid gate, memory or forward drop")
    trial = _stages(model)
    outputs = []
    for start in range(0, len(x), 4096):
        raw = x[start : start + 4096]
        z = reconstructed(d, raw, "weighted", "roundtrip")[0] if project_first else raw
        if not np.array_equal(
            z[:, ids].astype(np.float16).view(np.uint16),
            raw[:, ids].astype(np.float16).view(np.uint16),
        ):
            raise ValueError("Round-trip mismatch")
        codes = trial(z)

        def replay(rows):
            return predict(model, rows)

        y, _ = reconsider(d, raw, codes, replay)
        outputs.append(y)
    return np.vstack(outputs)


def main():
    import hashlib
    import json
    from argparse import ArgumentParser
    from pathlib import Path

    from portswitch_sr.audit import compare_x
    from portswitch_sr.physics import Trace

    parser = ArgumentParser(
        description="Offline half-precision review of one-step predictions on a labeled trace"
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Use a new report path")
    model = json.loads(args.model.read_bytes())
    cal = json.loads(args.calibration.read_bytes())
    data = Trace.read(args.trace)
    if data.names != model["inputs"] or data.channels != model["channels"]:
        raise ValueError("Trace schema differs from the coupled model")
    d = profile(data.names, data.channels, cal)
    _check_step(data.time, data.group, d.cal["dt"])
    binary = pack_history(data.X, data.names, dict.fromkeys(FAMILIES, 16))
    x = unpack_history(binary, data.names)
    raw = predict(model, x)
    original = predict(model, data.X)
    result = {
        "mode": "one_step",
        "experimental": True,
        "files": {
            k: hashlib.sha256(getattr(args, k).read_bytes()).hexdigest()
            for k in ("model", "trace", "calibration")
        },
    }
    for key, y in [
        ("direct", raw),
        ("cycle", review(model, cal, x, project_first=False)),
        ("combined", review(model, cal, x)),
    ]:
        counts = compare_x(data.y, raw, y, data.channels, data.group)
        counts["s_errors"] = int(np.sum(y != data.y))
        counts["s_diff_original"] = int(np.sum(y != original))
        counts["against_original"] = compare_x(
            data.y, original, y, data.channels, data.group
        )
        result[key] = counts
    with args.report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(
        "Direct and reviewed X errors:",
        result["direct"]["x_errors"],
        result["combined"]["x_errors"],
    )


if __name__ == "__main__":
    main()
