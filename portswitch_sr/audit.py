"""Paired audit of binary conducting states on the same labeled samples."""
import numpy as np


def _conducting(values, name):
    states = np.asarray(values)
    if states.ndim != 2 or not states.size:
        raise ValueError(f"{name} must be a nonempty rows-by-channels matrix")
    if (np.ma.is_masked(values) or states.dtype.kind not in 'biuf'
            or not ((states == 0) | (states == 1) | (states == 2)).all()):
        raise ValueError(f"{name} must use 0 off, 1 diode, 2 IGBT")
    return states > 0


def _group_rows(groups, rows):
    # Preserve mixed input types until validation. A string cast can hide
    # missing IDs or collapse two different groups onto the same JSON key.
    ids = np.asarray(groups, dtype=None if isinstance(groups, np.ndarray) else object)
    if ids.shape != (rows,) or np.ma.is_masked(groups):
        raise ValueError("Expected one group per row")
    if ids.dtype.kind in 'iuf':
        valid = np.isfinite(ids).all()
    else:
        valid = all(isinstance(g, str) and g.strip() for g in ids) or all(
            isinstance(g, (int, np.integer))
            or (isinstance(g, (float, np.floating)) and np.isfinite(g))
            for g in ids)
    if not valid:
        raise ValueError("Groups must be nonempty strings or finite numeric IDs")
    unique, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    keys = [str(g) for g in unique]
    if len(set(keys)) != len(keys):
        raise ValueError("Ambiguous group IDs")
    order = np.argsort(inverse.reshape(-1), kind='stable')
    return zip(keys, np.split(order, counts.cumsum()[:-1]))


def _counts(truth, baseline, candidate):
    before = baseline != truth
    after = candidate != truth

    def count(mask):
        return int(np.count_nonzero(mask))

    return dict(labels=int(truth.size),
                baseline_x_errors=count(before),
                baseline_false_on=count(before & baseline),
                baseline_false_off=count(before & truth),
                x_errors=count(after),
                false_on=count(after & candidate),
                false_off=count(after & truth),
                fixed=count(before & ~after),
                regressed=count(~before & after))


def compare_x(truth, baseline, candidate, channels, groups):
    """Compare aligned 0/1/2 state matrices, counting both 1 and 2 as ON.

    Unprefixed errors describe the candidate. A fixed label changes from
    wrong to correct and a regressed label changes from correct to wrong.
    Counts are reported overall, by channel, by group and by channel within
    each group. Group keys are strings for JSON round trips.
    """
    y = _conducting(truth, 'truth')
    old = _conducting(baseline, 'baseline')
    new = _conducting(candidate, 'candidate')
    if y.shape != old.shape or y.shape != new.shape:
        raise ValueError("State matrix shapes must match")
    names = np.asarray(channels, dtype=object)
    if (names.shape != (y.shape[1],) or np.ma.is_masked(channels)
            or not all(isinstance(s, str) and s.strip() for s in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected one unique nonempty channel name per column")

    def report(a, b, c):
        result = _counts(a, b, c)
        result['by_channel'] = {str(s): _counts(a[:, j], b[:, j], c[:, j])
                                for j, s in enumerate(names)}
        return result

    result = report(y, old, new)
    result['by_group'] = {key: report(y[idx], old[idx], new[idx])
                          for key, idx in _group_rows(groups, len(y))}
    return result
