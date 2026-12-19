"""Role-specific electrical comparisons for conduction and carrier searches."""
from functools import reduce

import numpy as np

from .physics import cost, op


def _magnitude(a, b):
    return op('abs', op('mul', a, b))


def _pair_roles(info):
    """Match branches only when the inferred AC voltage pairs partition them."""
    n = len(info['voltage'])
    mate = {}
    for line in info['lines']:
        options = info['pairs'][line]
        if len(options) != 1:
            raise ValueError('Need a unique branch pair for every AC port')
        a, b, _ = options[0]
        if a == b or a in mate or b in mate:
            raise ValueError('Overlapping branch pairs')
        mate[a], mate[b] = b, a
    if set(mate) != set(range(n)):
        raise ValueError('The inferred pairs must cover all branches')
    return mate


def contrast_atoms(info):
    """Yield one strict test per branch in channel order, using fit_ports output."""
    v = [key+'_prev' for key in info['voltage']]
    i = [key+'_prev' for key in info['current']]
    indices = range(len(v))
    if len(info['lines']) > 1:
        mate = _pair_roles(info)
        for j in indices:
            k = mate[j]
            yield op('gt', _magnitude(v[j], i[k]), _magnitude(v[k], i[j]))
        return

    line, = info['lines']
    pairs = info['pairs'][line]
    ac = {j for a, b, _ in pairs for j in (a, b)}
    dc = {j for row in info['W'] for j, x in enumerate(row) if x}
    if not ac or not dc or ac & dc or ac | dc != set(indices):
        raise ValueError('AC and DC roles must partition the branches')

    terms = []
    for a, b, scale in pairs:
        diff = op('sub', v[a], v[b])
        terms.append(diff if scale == 1 else op('mul', 1./scale, diff))
    u = reduce(lambda a, b: op('add', a, b), terms)
    if len(terms) > 1:
        u = op('mul', 1./len(terms), u)
    current = line+'_prev'
    for j in indices:
        if j in ac:
            yield op('gt', _magnitude(u, i[j]), _magnitude(current, v[j]))
        else:
            yield op('gt', _magnitude(u, current), _magnitude(v[j], i[j]))


def carrier_search(original, atoms, extras, bits, truth, fit, valid, steps, width, max_depth):
    """Use only this branch's observed, conducting and enabled carrier labels."""
    from .search import candidate_set

    old = original['expr']
    errors = (truth ^ bits(old)) & (fit | valid)
    markers = {expr for _, expr in extras}

    def uses_new_atom(expr):
        return expr in markers or (isinstance(expr, tuple) and
                                   any(uses_new_atom(child) for child in expr[1:]))

    best, rank = original, (errors.bit_count(), cost(old))
    proposed = rejected = 0
    for expr in candidate_set(atoms+extras, truth, fit, steps, width, max_depth):
        if not uses_new_atom(expr):
            continue
        proposed += 1
        with np.errstate(over='raise', invalid='raise'):
            diff = (truth ^ bits(expr)) & (fit | valid)
        if diff & ~errors or cost(expr) > cost(old):
            rejected += 1
            continue
        trial = diff.bit_count(), cost(expr)
        if trial < rank:
            rank = trial
            best = dict(expr=expr, source='carrier_contrast', nodes=trial[1],
                        fit_errors=(diff & fit).bit_count(),
                        validation_errors=(diff & valid).bit_count())
    return best, dict(proposals=proposed, rejected=rejected, replaced=best is not original,
                      before=(errors.bit_count(), cost(old)), after=rank)
