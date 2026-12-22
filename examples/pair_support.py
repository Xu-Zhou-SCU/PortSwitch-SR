"""Veto newly introduced simultaneous conduction of interchangeable diodes.

The support counts are empirical and belong to a particular training fold.
The veto does not force equality of the paired predictions or their paths.
"""

import numpy as np


def fit_pair_locks(trace, fit_groups, orders):
    """Collect support for 00, 01, 10 and 11 on actual fit groups only."""
    groups = set(fit_groups)
    mask = np.isin(trace.group, list(groups))
    if not mask.any() or set(np.unique(trace.group[mask])) != groups:
        raise ValueError("Missing fit group")
    on = trace.y[mask] > 0
    pairs = {}
    for order in orders:
        if sorted(order) != list(range(1, on.shape[1]+1)):
            raise ValueError("Expected one-based permutation")
        for i, target in enumerate(order):
            j = target - 1
            if i >= j or order[j] != i+1:
                continue
            if f'G{i+1}' in trace.names or f'G{j+1}' in trace.names:
                continue
            counts = np.bincount(2*on[:, i] + on[:, j], minlength=4)
            if counts[3] == 0 and counts[:3].min() > 0:
                pairs[i, j] = list(map(int, counts))
    return pairs


def protect(previous, proposal, pairs):
    """Keep the old state for a new turn-on if the proposal turns both on."""
    if previous.ndim != 2 or previous.shape != proposal.shape:
        raise ValueError("Expected aligned state matrices")
    reject = np.zeros(previous.shape, dtype=bool)
    for i, j in pairs:
        if not 0 <= i < j < proposal.shape[1]:
            raise ValueError("Expected distinct zero-based pair indices")
        both = (proposal[:, i] > 0) & (proposal[:, j] > 0)
        for k in (i, j):
            reject[:, k] |= both & (previous[:, k] == 0)
    return np.where(reject, previous, proposal), reject
