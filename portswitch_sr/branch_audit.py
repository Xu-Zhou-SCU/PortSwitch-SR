"""Check the voltage/current relation of each recorded switch state.

Run before treating recordings as the same device under a changed drive or
time step. Results are descriptive, in the input units. They are never
parameters for search or inference.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from .physics import Trace
from .port_law import step


def _line(current, voltage):
    """Fit V = intercept + slope * I. Keep unobservable states explicit."""
    if len(current) < 3:
        return dict(status="insufficient", slope=None, intercept=None, max_abs_error=None)
    x = current - current.mean()
    y = voltage - voltage.mean()
    span = np.max(np.abs(x))
    if span <= 32 * np.finfo(float).eps * np.max(np.abs(current)):
        return dict(status="constant_current", slope=None, intercept=None, max_abs_error=None)
    u = x / span
    slope = float((u @ y) / (u @ u) / span)
    intercept = float(voltage.mean() - slope * current.mean())
    error = float(np.max(np.abs(y - slope * x)))
    if not np.isfinite([slope, intercept, error]).all():
        raise ValueError("Non-finite branch fit")
    return dict(status="estimated", slope=slope, intercept=intercept, max_abs_error=error)


def audit(trace):
    """Use only synchronized previous measurements and recorded state histories."""
    if trace.time is None:
        raise ValueError("A recorded time axis is required")
    names = trace.names
    if trace.channels != [f"S{j+1}" for j in range(len(trace.channels))]:
        raise ValueError("Expected S1..Sn in measurement order")
    columns = {name: trace.X[:, k] for k, name in enumerate(names)}
    rows = []
    for group in np.unique(trace.group):
        ids = np.flatnonzero(trace.group == group)
        if np.any(np.diff(ids) != 1):
            raise ValueError("Each group must be contiguous")
        dt = step(trace.time[ids])
        drop = None
        if "vfvd" in columns:
            drops = columns["vfvd"][ids]
            if np.any(drops < 0) or np.any(drops != drops[0]):
                raise ValueError("Expected a constant nonnegative drop per group")
            drop = float(drops[0])
        for j, channel in enumerate(trace.channels, start=1):
            fields = [f"{prefix}{j}_prev" for prefix in ("s", "ice", "vce")]
            if not all(key in columns for key in fields):
                raise ValueError(f"Missing state, current or voltage history for {channel}")
            states, current, voltage = (columns[key][ids] for key in fields)
            if (not np.isin(states, [0, 1, 2]).all()
                    or not np.array_equal(states[1:], trace.y[ids[:-1], j-1])):
                raise ValueError(f"Misaligned previous states for {channel}")
            for state in (0, 1, 2):
                use = states == state
                fit = _line(current[use], voltage[use])
                rows.append(dict(group=group.item(), dt_seconds=dt, vfvd=drop, channel=channel,
                                 state=state, count=int(use.sum()), **fit))
    return rows


def compare(rows, references):
    """Align by drop, channel and state, never by group number or row index.

    The reference may span multiple splits. Repeated operating points must
    be resolved explicitly before comparison. A missing fit is not a match.
    """
    def key(row):
        return row["vfvd"], row["channel"], row["state"]

    index = {}
    for row in references:
        k = key(row)
        if k in index:
            raise ValueError("Ambiguous reference for one drop, channel and state")
        index[k] = row

    result = []
    for row in rows:
        ref = index.get(key(row))
        status = "unmatched"
        ratio = None
        if ref is not None:
            status = "unobserved"
            if row["status"] == ref["status"] == "estimated":
                status = "zero_reference"
                if ref["slope"] != 0.:
                    ratio = row["slope"] / ref["slope"]
                    if not np.isfinite(ratio):
                        raise ValueError("Non-finite slope ratio")
                    status = "compared"
        result.append(dict(row, comparison=status, slope_ratio=ratio,
                           reference_dt_seconds=ref["dt_seconds"] if ref else None,
                           reference_slope=ref["slope"] if ref else None,
                           reference_intercept=ref["intercept"] if ref else None))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="PortSwitch-SR trace NPZ")
    parser.add_argument("output", type=Path, help="New CSV report")
    parser.add_argument("--reference", type=Path, nargs="+",
                        help="Compare against one or more reference NPZ splits")
    args = parser.parse_args()
    rows = audit(Trace.read(args.input))
    if args.reference:
        refs = [entry for p in args.reference for entry in audit(Trace.read(p))]
        rows = compare(rows, refs)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
