"""Audit dimensionless port comparisons on fixed development predictions.

Run from the source checkout with a development NPZ and aligned uint8 or
int8 state matrix in an NPY file. Use 0 off, 1 diode and 2 controlled.
Feedback mode uses the supplied predictions to reconstruct prior states.
The output is a conflict count. No predictor or threshold is fitted.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np

from portswitch_sr.comparison_bound import _measurements, _partition
from portswitch_sr.physics import Trace


def _packed(arrays):
    chunks = []
    width = 0
    for a in arrays:
        width += a.shape[1]
        chunks.append(np.packbits(a, axis=1))
    if not chunks:
        raise ValueError("No comparisons")
    return width, np.column_stack(chunks)


def _compare(a, b):
    yield a > b
    yield a < b


def _relative(a, b):
    """Compare relative change and retention, without dividing at zero."""
    u, w = a
    v, z = b
    yield from _compare(abs(u-w)*abs(z), abs(w)*abs(v-z))
    yield from _compare(abs(u)*abs(z), abs(w)*abs(v))


def _increments(a, b):
    u, w = a
    v, z = b
    yield from _compare(abs(u-w), abs(v))
    yield from _compare(abs(u), abs(v-z))
    yield from _compare(abs(u-w), abs(v-z))


def _pairs(a):
    for j in range(a[0].shape[1]-1):
        yield tuple(v[:, j:j+1] for v in a), tuple(v[:, j+1:] for v in a)


def _columns(a):
    for j in range(a[0].shape[1]):
        yield tuple(v[:, j:j+1] for v in a)


def _residuals(a, b, port):
    u, w = a
    v, z = b
    p, q = port
    for x, y, ref in [(u, v, p), (u-w, v-z, p-q)]:
        yield from _compare(abs(x+y), abs(ref))
        yield from _compare(abs(x-y), abs(ref))


def _classes(matrix):
    rows = np.ascontiguousarray(matrix)
    keys = rows.view(np.dtype((np.void, rows.shape[1]))).ravel()
    ids = np.unique(keys, return_inverse=True)[1].reshape(-1)
    return np.ascontiguousarray(ids, dtype=np.uint64).view(np.uint8).reshape(len(rows), 8)


def port_classes(data):
    """Compute five independent families of history comparisons.

    Each value is a pair of bit count and opaque within-dataset class IDs.
    IDs need only preserve equality and cannot be compared across datasets.
    """
    x = np.asarray(data.X, dtype=np.float64)
    names = data.names
    n = len(data.channels)
    if (n < 2 or x.shape != (len(x), len(names)) or not len(x)
            or len(set(names)) != len(names) or not np.isfinite(x).all()):
        raise ValueError("Expected finite, unique histories for at least two devices")
    cols = dict(zip(names, x.T))

    def history(keys):
        if not keys:
            raise ValueError("Expected branch, line and rail histories")
        try:
            return tuple(np.column_stack([cols[k+lag] for k in keys])
                         for lag in ("_prev", "_prev2"))
        except KeyError as e:
            raise ValueError(f"Missing history {e.args[0]}") from e

    i, v = [history([f"{k}{j+1}" for j in range(n)]) for k in ("ice", "vce")]
    line, rail = [history([s[:-5] for s in names if re.fullmatch(k+"_prev", s)])
                  for k in (r"io[0-9]*", r"Udc[pn][0-9]+")]
    pairs = [(i, line), (v, rail)]
    with np.errstate(over="raise", invalid="raise", under="raise"):
        groups = {
            "D": (a for branches, ports in pairs for p in _columns(ports)
                  for a in _increments(branches, p)),
            "R": (a for branches, ports in pairs for p in _columns(ports)
                  for a in _relative(branches, p)),
            "P": (a for left, right in [(i, v), *((line, p) for p in _columns(rail))]
                  for a in _relative(left, right)),
            "M": (a for branches in (i, v) for left, right in _pairs(branches)
                  for a in _relative(left, right)),
            "K": (a for branches, ports in pairs for p in _columns(ports)
                  for left, right in _pairs(branches) for a in _residuals(left, right, p))
        }
        result = {}
        for key, group in groups.items():
            width, packed = _packed(group)
            result[key] = width, _classes(packed)
    return result


def _report(data, states, feedback, classes):
    x = np.array(data.X, dtype=np.float64, copy=True)
    n = len(data.channels)
    if states.shape != data.y.shape or not np.isin(states, [0, 1, 2]).all():
        raise ValueError("Supply one complete 0/1/2 prediction per row and channel")
    changes = np.r_[True, data.group[1:] != data.group[:-1]]
    if len(np.unique(data.group)) != int(changes.sum()):
        raise ValueError("Noncontiguous development groups")
    if feedback:
        ix = [data.names.index(f"s{j+1}_prev") for j in range(n)]
        k = np.flatnonzero(~changes)
        x[np.ix_(k, ix)] = states[k-1]
    pred = states > 0
    y = data.y > 0
    with np.errstate(over="raise", invalid="raise"):
        bits, packed = _packed(_measurements(x, data.names, n))
    base = _classes(np.column_stack((np.packbits(pred, axis=1), packed)))
    groups = [(str(g), data.group == g) for g in np.unique(data.group)]
    reports = {}
    for family, additions in [("B", []), *((f, [f]) for f in classes), ("U", list(classes))]:
        signature = np.column_stack([base] + [classes[f][1] for f in additions])
        report = _partition(signature, y, pred, data.channels)
        report["bits"] = bits + n + sum(classes[f][0] for f in additions)
        report["by_group"] = {
            k: _partition(signature[ix], y[ix], pred[ix], data.channels) for k, ix in groups}
        reports[family] = report
    return reports


def audit(data, states, *, feedback=False):
    """Pool all groups, then recalculate each group on its own."""
    return _report(data, np.asarray(states), feedback, port_classes(data))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--feedback", action="store_true")
    args = parser.parse_args(argv)
    raw, source = args.development.read_bytes(), args.predictions.read_bytes()
    data = Trace.read(io.BytesIO(raw))
    states = np.load(io.BytesIO(source), allow_pickle=False)
    result = audit(data, states, feedback=args.feedback)
    record = dict(scope="fixed_development_predictions", feedback=args.feedback,
                  data_sha256=sha256(raw).hexdigest(), states_sha256=sha256(source).hexdigest(),
                  comparisons=result)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
