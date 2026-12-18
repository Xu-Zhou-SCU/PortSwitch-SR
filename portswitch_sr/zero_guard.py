"""Shorten tests of signed zero on finite, direct measurements.

No new primitive is required. Negative zero is the unique finite input
whose sign bit is set while the input is not strictly negative. Its
opposite has neither a sign bit nor a strictly positive value.
"""
from .physics import freeze, op


def validate_zero(mode, recovery):
    if mode not in ('off', 'ray', 'split'):
        raise ValueError("Expected zero_guard off, ray or split")
    if mode != 'off' and recovery == 'off':
        raise ValueError("zero_guard needs history recovery")


def _terms(expr):
    if isinstance(expr, tuple) and expr[0] == 'and':
        return _terms(expr[1]) + _terms(expr[2])
    return [expr]


def _and(terms):
    if not terms:
        return 1.
    result = terms[0]
    for term in terms[1:]:
        result = op('and', result, term)
    return result


def _match(terms, name):
    zero = op('not', op('pos', op('abs', name)))
    negative = op('signbit', name)
    positive = op('not', negative)
    if zero in terms and ((negative in terms) != (positive in terms)):
        sign = negative if negative in terms else positive
        return sign == negative, [v for v in terms if v not in (zero, sign)]
    return None


def _shorten(terms, inputs):
    # Match only direct input leaves. Arithmetic can overflow to NaN.
    result = []
    for name in inputs:
        found = _match(terms, name)
        if found is not None:
            negative, terms = found
            sign = op('signbit', name)
            result.append(op('gt', sign, op('neg', name)) if negative else
                          op('not', op('or', sign, op('pos', name))))
    return _and(result + terms)


def rewrite_zero(expression, inputs, mode):
    """Rewrite a cascade of measured-zero guards with one common fallback.

    Every selected branch and test stays present for eager checked inverses.
    Reject the entire rewrite if any arm lacks an explicit signed-zero test.
    """
    if mode == 'off':
        return expression
    if mode not in ('ray', 'split'):
        raise ValueError("Expected zero_guard off, ray or split")
    expr = freeze(expression)
    branches = []
    while isinstance(expr, tuple) and expr[0] == 'where':
        branches.append((_terms(expr[1]), expr[2]))
        expr = expr[3]
    if not branches or not isinstance(expr, str) or expr not in inputs:
        return expression
    raw = expr
    result = {True: raw, False: raw}
    single = raw
    for terms, value in reversed(branches):
        test = _match(terms, raw)
        if test is None:
            return expression
        polarity, rest = test
        if mode == 'ray':
            single = op('where', _shorten(terms, inputs), value, single)
        else:
            result[polarity] = op('where', _shorten(rest, inputs), value, result[polarity])
    if mode == 'ray':
        return single
    return op('where', op('pos', op('abs', raw)), raw,
              op('where', op('signbit', raw), result[True], result[False]))
