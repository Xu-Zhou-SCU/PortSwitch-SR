"""Experimental signed, order-two symmetry of a complete training trace."""

import numpy as np

from .physics import Trace


def validate_phase(phase, enabled, coupled):
    if phase not in ('shared', 'direction', 'paired'):
        raise ValueError("Unknown mirror_phase")
    if phase != 'shared' and (enabled is not True or coupled == 'off'):
        raise ValueError("Non-shared phases require mirror_training and x_coupled")


def reversal(names, channels, symmetries):
    """Require one declared polarity reversal that undoes itself at every lag."""
    from .search import permute

    choices = [spec for spec in symmetries if spec.get('reverse')]
    if len(choices) != 1:
        raise ValueError("Expected one signed symmetry")
    mapping, order = permute(names, choices[0], len(channels))
    indices, signs = [], []
    for name in names:
        expr = mapping.get(name, name)
        if isinstance(expr, tuple):
            if expr[:2] != ('mul', -1.):
                raise ValueError("Only signed permutations are supported")
            indices.append(names.index(expr[2]))
            signs.append(-1)
        else:
            indices.append(names.index(expr))
            signs.append(1)
    if (any(indices[k] != j or signs[j] != signs[k] for j, k in enumerate(indices))
            or any(order[k-1] != j+1 for j, k in enumerate(order))):
        raise ValueError("The signed map must be an involution")
    return np.asarray(indices), np.asarray(signs), np.asarray(order) - 1


def mirror(data, symmetries):
    """Swap inputs, outputs and histories together, including the sign of zero."""
    columns, signs, outputs = reversal(data.names, data.channels, symmetries)
    return Trace(data.X[:, columns] * signs, data.names, data.y[:, outputs],
                 data.channels, data.group.copy(),
                 None if data.time is None else data.time.copy())


def augment(data, symmetries):
    """Call only after the outer split. Equal-length groups share inner windows."""
    flipped = mirror(data, symmetries)
    _, group = np.unique(data.group, return_inverse=True)
    group = group.reshape(-1)
    return Trace(np.concatenate((data.X, flipped.X)), data.names,
                 np.concatenate((data.y, flipped.y)), data.channels,
                 np.concatenate((group, group + len(np.unique(group)))),
                 None if data.time is None else np.tile(data.time, 2))
