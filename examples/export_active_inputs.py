"""Create a narrower scalar interface for a PortSwitch-SR model.

Only use this export when the caller can supply the indicated inputs directly.
The full interface checks all original columns for finite values. This narrower
one checks only the columns listed in columns.json. It does not pack rows.
"""
import argparse
import json
from pathlib import Path

from portswitch_sr.compact import factored_kernel, simplify, _kernel
from portswitch_sr.export import _graph, export


def narrow(model):
    reduced, _, stats = factored_kernel(simplify(model))
    used = sorted({node[1] for node in _graph(reduced)[0] if node[0] == 'input'})
    if not used:
        raise ValueError('No active inputs')
    result = dict(reduced, inputs=[reduced['inputs'][k] for k in used])
    source, _ = _kernel(result, coded=True, short_first=not stats['repeated_nodes'],
                        wide=bool(stats['repeated_nodes']))
    return result, source, used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('new_folder', type=Path)
    args = parser.parse_args()
    original = json.loads(args.model.read_bytes())
    m, src, indices = narrow(original)
    target = args.new_folder
    target.mkdir(parents=True, exist_ok=False)
    export(m, target, c_source=src)
    fields = dict(zero_based=indices, inputs=m['inputs'], original_width=len(original['inputs']),
                  scope='Prepacked scalar interface. Validate omitted inputs upstream if required.')
    for filename, data in [('columns.json', fields), ('model.json', m)]:
        with (target/filename).open('x', encoding='utf8') as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
    with (target/'model.cpp').open('x', encoding='ascii') as stream:
        stream.write(src)


if __name__ == '__main__':
    main()
