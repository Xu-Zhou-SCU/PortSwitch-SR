"""Write a separate diagnostic C99 kernel and its common scalar graph.

python -m examples.polish_export model.json new_directory
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from portswitch_sr.compact import factored_kernel
from portswitch_sr.dual_factor import polished_kernel
from portswitch_sr.export import _graph, export
from portswitch_sr.simplify import simplify


def run(model, output):
    raw = Path(model).read_bytes()
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError('Choose a new output directory')
    reduced = simplify(json.loads(raw))
    prior, baseline, _ = factored_kernel(reduced)
    graph, code, _ = polished_kernel(reduced)

    def stats(g, c):
        nodes, _ = _graph(g)
        ops = sum(node[0] not in ('literal', 'input') for node in nodes)
        return dict(operators=ops, source_sha256=sha256(c.encode('ascii')).hexdigest())

    summary = dict(input_sha256=sha256(raw).hexdigest(), prior=stats(prior, baseline),
                   trial=stats(graph, code))
    output.mkdir()
    export(graph, output, c_source=code)
    # Record the on-disk bytes, including any platform line endings.
    summary['file_sha256'] = sha256((output/'model.c').read_bytes()).hexdigest()
    for name, obj in [('model.json', graph), ('summary.json', summary)]:
        with (output/name).open('x', encoding='utf8') as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write('\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    try:
        report = run(**vars(parser.parse_args()))
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))
    print('Shared operators', report['prior']['operators'], '->', report['trial']['operators'])
