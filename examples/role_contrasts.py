"""Export two comparable C99 diagnostic kernels for a single AC port.

python -m examples.role_contrasts development.npz examples/flow32_npc.json new_dir

Output bits describe electrical comparisons. They are not device states.
"""
import argparse
from functools import reduce
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.derive_ports import run as derive
from portswitch_sr.export import _assignments, _graph
from portswitch_sr.physics import op


def contrasts(info, names, *, compact):
    """Build a shared graph from the output of fit_ports, without targets."""
    if len(info['lines']) != 1:
        raise ValueError('Expected exactly one AC port')
    line, = info['lines']
    pairs = info['pairs'][line]
    n = len(info['voltage'])
    ac = {j for a, b, _ in pairs for j in (a, b)}
    dc = {j for row in info['W'] for j, v in enumerate(row) if v}
    if not ac or not dc or ac & dc or ac | dc != set(range(n)):
        raise ValueError('AC and DC roles must partition the branches')

    def history(lag):
        voltage = [key+lag for key in info['voltage']]
        current = [key+lag for key in info['current']]
        terms = []
        for a, b, scale in pairs:
            diff = op('sub', voltage[a], voltage[b])
            terms.append(diff if scale == 1 else op('mul', 1./scale, diff))
        u = reduce(lambda a, b: op('add', a, b), terms)
        if len(terms) > 1:
            u = op('mul', 1./len(terms), u)
        return u, line+lag, voltage, current

    def product(a, b):
        return op('abs', op('mul', a, b))

    u, i, voltage, current = history('_prev')
    w, h, prev_v, prev_i = history('_prev2')
    labels, rules = [], []
    for j, (v, t) in enumerate(zip(voltage, current)):
        level = product(u, t), product(i, v)
        power = product(u, i), product(v, t)
        if compact:
            label, (a, b) = ('level', level) if j in ac else ('power', power)
            rules.append(op('gt', a, b))
            labels.append(f'{label}{j+1}')
        else:
            change = (product(op('sub', u, w), op('sub', t, prev_i[j])),
                      product(op('sub', i, h), op('sub', v, prev_v[j])))
            for label, (a, b) in [('level', level), ('change', change), ('power', power)]:
                rules.extend([op('gt', a, b), op('gt', b, a)])
                labels.extend([f'{label}{j+1}', f'reverse_{label}{j+1}'])
    return dict(inputs=names, channels=labels, rules=rules)


def kernel(graph):
    nodes, outputs = _graph(graph)
    count = sum(q[0] not in ('input', 'literal') for q in nodes)
    n = len(graph['inputs'])
    lines = ['#include <math.h>', '',
             f'/* {n} readings in schema order, {len(outputs)} comparison bits. */',
             'int step(const double *x, int *bits) {',
             '    if (!x || !bits) return 1;',
             f'    for (int j = 0; j < {n}; ++j) if (!isfinite(x[j])) return 1;',
             f'    double t[{len(nodes)}];']
    for k, assignment in enumerate(_assignments(nodes, 'c')):
        lines.append(assignment)
        if nodes[k][0] in ('mul', 'add', 'sub'):
            lines.append(f'    if (!isfinite(t[{k}])) return 1;')
    lines.extend(f'    bits[{j}] = (int)t[{k}];' for j, k in enumerate(outputs))
    return '\n'.join(lines+['    return 0;', '}', '']), count


def run(training, plan, output):
    from hashlib import sha256
    from io import BytesIO
    import numpy as np
    with TemporaryDirectory() as tmp:
        report = derive(training, plan, Path(tmp)/'ports.json')
    raw = Path(training).read_bytes()
    if sha256(raw).hexdigest() != report['data_sha256']:
        raise ValueError('Input changed during export')
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        names = data['names'].tolist()
    info = report['model']
    summary = dict(inputs=names, data_sha256=report['data_sha256'],
                   config_sha256=report['config_sha256'], scope='comparisons_only')
    sources = {}
    for key in ('full', 'roles'):
        graph = contrasts(info, names, compact=key == 'roles')
        sources[key], count = kernel(graph)
        summary[key] = dict(bits=graph['channels'], operators=count)
    output = Path(output)
    output.mkdir()
    for name, code in sources.items():
        (output/(name+'.c')).write_bytes(code.encode('ascii'))
    (output/'schema.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('training', 'plan', 'output'):
        parser.add_argument(key, type=Path)
    try:
        result = run(**vars(parser.parse_args()))
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))
    for kind in ('full', 'roles'):
        print(kind, len(result[kind]['bits']), 'bits,', result[kind]['operators'], 'operators')
