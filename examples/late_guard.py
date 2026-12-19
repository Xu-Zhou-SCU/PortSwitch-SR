"""Compare two complete development fits before any holdout use.

Use recorded state for one-step predictions. Feedback replay must use
each model's own state predictions after group initialization.
The rule selected here is fixed for the entire model and every operating
condition. Input precision variants are supplied by the caller.
"""
from itertools import product


def select(records, prior_ops, trial_ops):
    """Take a smaller or more accurate fit only if all checks are present."""
    required = set(product(('nominal', 'fp32', 'fp16', 'sig4', 'current32', 'voltage32'),
                           ('one_step', 'feedback')))
    if set(records) != required:
        raise ValueError("Incomplete precision or replay coverage")
    if any(type(n) is not int or n < 0 for n in (prior_ops, trial_ops)):
        raise ValueError("Invalid operator count")
    reasons = set()
    count = None
    improved = trial_ops < prior_ops
    if trial_ops > prior_ops:
        reasons.add('complexity')
    for (fmt, mode), row in records.items():
        fields = ('labels', 'baseline_x_errors', 'x_errors', 'false_on', 'false_off',
                  'fixed', 'regressed', 's_prior', 's_errors')
        if any(type(row.get(k)) is not int or row[k] < 0 for k in fields):
            raise ValueError("Invalid paired counters")
        n, old, new, fp, fn, fixed, added, old_s, new_s = (row[k] for k in fields)
        if count is None:
            count = n
        if (n != count or not n or not fixed <= old <= old_s <= n or
                not added <= new <= new_s <= n or added + old > n or
                new != old - fixed + added or fp + fn != new):
            raise ValueError("Inconsistent paired counters")
        if added:
            reasons.add('new_x')
        if fmt == 'nominal':
            if new_s > old_s:
                reasons.add('more_s')
            if new > 9:
                reasons.add('over_limit')
            improved |= new < old or new_s < old_s
    if not improved:
        reasons.add('no_gain')
    return dict(use_trial=not reasons, reasons=sorted(reasons))
