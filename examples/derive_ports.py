"""Learn two-voltage port directions on unlabelled development histories.

python -m examples.derive_ports development.npz examples/share31_npc.json out.json
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from portswitch_sr.dual_ports import directions, fit_ports
from portswitch_sr.search import permute


def run(training, plan, output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError('Choose a new output file')
    raw = Path(training).read_bytes()
    config = Path(plan).read_bytes()
    specs = json.loads(config)['common']['symmetries']
    if not isinstance(specs, list) or not specs:
        raise ValueError('Supply at least one signed permutation')
    n = len(specs[0]['channels'])
    if any(any(type(j) is not int for j in spec['channels']) for spec in specs):
        raise ValueError('Use one-based integer channel indices')
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        if len(f.files) != len(set(f.files)):
            raise ValueError('Repeated input fields')
        x, names, groups = f['X'], f['names'], f['group']
    if (x.ndim != 2 or x.dtype.kind != 'f' or not np.isfinite(x).all()
            or names.dtype.kind != 'U' or names.shape != (x.shape[1],)
            or len(set(names)) != len(names) or groups.shape != (len(x),)):
        raise ValueError('Expected finite electrical columns with unique names and row groups')
    names = names.tolist()
    actions = [permute(names, spec, n)[0] for spec in specs]
    info = fit_ports(dict(zip(names, x.T)), groups, n, actions)
    measured = {}
    for lag in ['_prev', '_prev2']:
        v = x[:, [names.index(k+lag) for k in info['voltage']]]
        measured[lag] = {}
        for rule in ('unanimous', 'skip_ties'):
            signs = directions(info, v, skip_ties=(rule == 'skip_ties'))
            measured[lag][rule] = {
                key: dict(positive=int((col > 0).sum()), negative=int((col < 0).sum()),
                          abstained=int((col == 0).sum()))
                for key, col in zip(info['lines'], signs.T)}
    report = dict(scope='fitting_histories_only', data_sha256=sha256(raw).hexdigest(),
                  config_sha256=sha256(config).hexdigest(), rows=len(x),
                  model=info, counts=measured)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with output.open('x', encoding='utf8') as f:
        f.write(payload+'\n')
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('training', 'plan', 'output'):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    try:
        record = run(**vars(args))
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError) as exc:
        cli.error(str(exc))
    print('Branch ranks', *record['model']['ranks'])
    for port, pairs in record['model']['pairs'].items():
        print(port, ' = '.join(f'(v{a+1} - v{b+1})/{r}' for a, b, r in pairs))


if __name__ == '__main__':
    main()
