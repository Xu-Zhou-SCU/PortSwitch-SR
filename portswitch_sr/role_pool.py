"""Fit a Boolean conduction template across declared signed role permutations.

All targets are recorded outputs of the training trace. No new labels are
assigned to swapped inputs. Aligned roles share timestamps and sample masks.
"""
from .physics import cost


def validate_pool(mode, symmetries):
    if mode not in ('off', 'joint', 'protected', 'conduction', 'compact', 'anchor', 'orbit_anchor'):
        raise ValueError('role_pool must be off, joint, protected, conduction, compact, anchor or orbit_anchor')
    if mode != 'off' and not symmetries:
        raise ValueError('role_pool needs declared symmetries')


def independent_winners(jobs, bits):
    """Freeze the winning conduction expression of each native candidate pool.

    Match the tree-cost frontier and tie breaks used by search.fit. Run before
    adding transferred expressions. Never compare one role with another role's
    untransformed truth vector.
    """
    import numpy as np
    result = {}
    for (j, task), (fit, valid, truth, pool) in jobs.items():
        if task != 'on':
            continue
        scored = []
        for expr in pool:
            try:
                with np.errstate(over='raise', invalid='raise'):
                    delta = bits(expr) ^ truth
            except FloatingPointError:
                continue
            scored.append((cost(expr), (delta & fit).bit_count(),
                           (delta & valid).bit_count(), expr, delta))
        frontier = []
        for row in sorted(scored, key=lambda r: r[:3]):
            if not frontier or row[1] < frontier[-1][1]:
                frontier.append(row)
        if not frontier:
            raise ValueError('No finite native conduction candidate')
        best = min(frontier, key=lambda r: (r[2] if valid else r[1], r[1], r[0]))
        nodes, tr, va, expr, errors = best
        result[j] = (dict(source=pool[expr], expr=expr, nodes=nodes,
                          fit_errors=tr, validation_errors=va), errors & (fit | valid))
    return result


def choose_anchored(j, jobs, mappings, bits, anchors, candidates, mode):
    """Require a subset of each recipient's original errors, before refinement.

    In orbit mode the same expression must also satisfy the masks for the
    declared images of this role. Unchanged native rules are always available.
    A pair of aggregate counts cannot establish this subset relationship.
    """
    import numpy as np
    from .search import transform

    if mode not in ('anchor', 'orbit_anchor'):
        raise ValueError('Expected anchor or orbit_anchor')
    native, _ = anchors[j]
    fit, valid, truth, pool = jobs[j, 'on']
    targets = [({}, j)]
    if mode == 'orbit_anchor':
        targets.extend((mapping, order[j] - 1) for mapping, order in mappings)
    options = dict(pool)
    for expr in candidates:
        options.setdefault(expr, 'role_pool')
    best = native
    rank = (native['validation_errors'], native['fit_errors'], native['nodes'])
    accepted = veto = mapped_veto = invalid = 0
    for expr, origin in options.items():
        if expr == native['expr'] or cost(expr) > native['nodes']:
            continue
        try:
            with np.errstate(over='raise', invalid='raise'):
                for index, (mapping, dest) in enumerate(targets):
                    tr, va, label, _ = jobs[dest, 'on']
                    err = (bits(transform(expr, mapping)) ^ label) & (tr | va)
                    if err & ~anchors[dest][1]:
                        if index:
                            mapped_veto += 1
                        else:
                            veto += 1
                        break
                    if index == 0:
                        local = err
                else:
                    accepted += 1
                    trial = ((local & valid).bit_count(), (local & fit).bit_count(), cost(expr))
                    if trial < rank:
                        best = dict(expr=expr, source=origin, nodes=trial[2],
                                    fit_errors=trial[1], validation_errors=trial[0])
                        rank = trial
        except FloatingPointError:
            invalid += 1
    return best, dict(roles=len(targets), proposals=len(options), accepted=accepted,
                      veto=veto, mapped_veto=mapped_veto, invalid=invalid,
                      replaced=best is not native,
                      before=[native['validation_errors'], native['fit_errors'], native['nodes']],
                      after=list(rank))


def pool_roles(jobs, mappings, bits, rows, mode, steps, width, max_depth, atoms, *, shield=False, anchors=None):
    """Generate joint proposals from the common grammar without fitted thresholds."""
    from .search import candidate_set, transform

    # Each block uses the same real rows, with inputs and outputs relabelled
    # together. Reuse packed histories for every source channel.
    block = (1 << rows) - 1
    offsets = range(0, (1 + len(mappings))*rows, rows)

    def join(values):
        return sum((value & block) << k for k, value in zip(offsets, values))

    def aligned(expr, first):
        return join([first] + [bits(transform(expr, m)) for m, _ in mappings])

    bank = [(aligned(expr, original), expr) for original, expr in atoms]
    proposals = {}
    for (j, task), (fit, check, truth, _) in jobs.items():
        if task != 'on':
            continue
        comparisons = [jobs[order[j]-1, task] for _, order in mappings]
        target = join([truth] + [v[2] for v in comparisons])
        training = join([fit] + [v[0] for v in comparisons])
        validation = join([check] + [v[1] for v in comparisons])
        candidates = list(candidate_set(bank, target, training, steps, width, max_depth))
        proposals[j] = (target, training, validation, candidates)

    def select(j, original):
        target, fit, valid, candidates = proposals[j]

        if mode in ('anchor', 'orbit_anchor'):
            if anchors is None or shield:
                raise ValueError('Anchored roles require a single native reference')
            return choose_anchored(j, jobs, mappings, bits, anchors, candidates, mode)

        def score(expr):
            errors = aligned(expr, bits(expr)) ^ target
            native = errors & (fit | valid)
            if not shield:
                native &= block
            rank = ((errors & (valid or fit)).bit_count(),
                    (errors & fit).bit_count(), cost(expr))
            return native, rank

        best = original['expr']
        base, before = score(best)
        best_rank = before
        rejected = 0
        for e in candidates:
            native, rank = score(e)
            if (shield or mode == 'protected') and (native & ~base or cost(e) > original['nodes']):
                rejected += 1
                continue
            if rank < best_rank:
                best, best_rank = e, rank
        # Compare the winning joint proposal against the native expression.
        # Requiring a smaller tree does not guarantee a smaller final DAG.
        if mode == 'compact' and not shield and best != original['expr'] and cost(best) >= original['nodes']:
            best, best_rank = original['expr'], before
            rejected += 1
        report = dict(roles=len(offsets), proposals=len(candidates), rejected=rejected,
                      before=before, after=best_rank, replaced=best != original['expr'])
        if not report['replaced']:
            return original, report
        diff = bits(best) ^ target
        selected = dict(source='role_pool', expr=best, nodes=cost(best),
                        fit_errors=(diff & fit & block).bit_count(),
                        validation_errors=(diff & valid & block).bit_count())
        return selected, report

    return select
