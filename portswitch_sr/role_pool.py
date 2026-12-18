"""Fit a Boolean conduction template across declared signed role permutations.

All targets are recorded outputs of the training trace. No new labels are
assigned to swapped inputs. Aligned roles share timestamps and sample masks.
"""
from .physics import cost


def validate_pool(mode, symmetries):
    if mode not in ('off', 'joint', 'protected', 'conduction', 'compact'):
        raise ValueError('role_pool must be off, joint, protected, conduction or compact')
    if mode != 'off' and not symmetries:
        raise ValueError('role_pool needs declared symmetries')


def pool_roles(jobs, mappings, bits, rows, mode, steps, width, max_depth, atoms, *, shield=False):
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
