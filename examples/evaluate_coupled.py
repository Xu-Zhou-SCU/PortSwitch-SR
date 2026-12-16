"""Leave one complete development trajectory out, fit, then replay both modes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from portswitch_sr import coupled
from portswitch_sr.physics import Trace


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write('\n')


def inputs(trace, mask):
    x = trace.X[mask]

    def ports(key, tail):
        names = [f'{key}{k+1}{tail}' for k in range(len(trace.channels))]
        return x[:, [trace.names.index(n) for n in names]]

    def single(name):
        return x[:, [trace.names.index(name)]]

    return dict(g=ports('G', ''), gp=ports('G', '_prev'),
                v=ports('vce', '_prev'), v2=ports('vce', '_prev2'),
                i=ports('ice', '_prev'), i2=ports('ice', '_prev2'),
                dc=single('udc_prev'), dc2=single('udc_prev2'),
                vf=single('vfvd')), ports('s', '_prev')


def counts(y, p, names):
    by_channel = {}
    for name, a, b in zip(names, y.T, p.T):
        by_channel[name] = dict(labels=len(a), false_on=int(((a == 0) & (b > 0)).sum()),
                                false_off=int(((a > 0) & (b == 0)).sum()),
                                s_errors=int((a != b).sum()))
    return by_channel


def run(source, out):
    before = digest(source)
    trace = Trace.read(source)
    with np.load(source, allow_pickle=False) as raw:
        time = raw['time']
    ids = np.unique(trace.group)
    if len(ids) < 2 or trace.group.dtype.kind not in 'iu' or time.shape != trace.group.shape:
        raise ValueError('Need at least two integer groups and aligned timestamps')
    for group in ids:
        rows = np.flatnonzero(trace.group == group)
        if len(rows) < 2 or np.any(np.diff(rows) != 1):
            raise ValueError('Each group must be one uninterrupted trajectory')
    out.mkdir(parents=True, exist_ok=False)
    folds = []
    for k, group in enumerate(ids):
        mask = trace.group == group
        history, previous = inputs(trace, ~mask)
        model, audit = coupled.fit(history, previous, time[~mask], trace.group[~mask])
        folder = out / str(k)
        folder.mkdir()
        write(folder / 'model.json', model)
        write(folder / 'audit.json', audit)
        model = json.loads((folder / 'model.json').read_bytes())
        val, prev = inputs(trace, mask)
        dt = audit['calibrated_parameters']['dt']
        if not np.allclose(np.diff(time[mask]), dt, rtol=1e-6, atol=1e-13):
            raise ValueError('Sampling periods differ or rows are missing')
        older = coupled.reconstruct_older(model, val)
        if not np.array_equal(older[1:], prev[:-1]):
            raise ValueError('Second history cannot be reconstructed unambiguously')
        one = coupled.predict(model, val, prev, older)
        feedback = coupled.feedback(model, val, prev[0], older[0], max_passes=40)
        np.savez(folder / 'predictions.npz', one_step=one, feedback=feedback)
        if not np.array_equal(prev[1:], trace.y[mask][:-1]):
            raise ValueError('Previous-state history and targets are not aligned')
        folds.append(dict(group=int(group), directory=str(k),
                          sha256={p.name: digest(p) for p in folder.iterdir()},
                          one_step=counts(trace.y[mask], one, trace.channels),
                          feedback=counts(trace.y[mask], feedback, trace.channels)))
    if digest(source) != before:
        raise RuntimeError('Development data changed during evaluation')
    totals = {}
    for mode in ('one_step', 'feedback'):
        rows = [r for fold in folds for r in fold[mode].values()]
        summary = {key: sum(v[key] for v in rows) for key in rows[0]}
        if summary['labels'] != trace.y.size:
            raise RuntimeError('Incomplete group coverage')
        summary['x_errors'] = summary['false_on'] + summary['false_off']
        totals[mode] = summary
    write(out / 'report.json', dict(development_sha256=before,
                                    module_sha256=digest(Path(coupled.__file__)),
                                    folds=folds, totals=totals))
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('development', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = run(args.development, args.out)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(any(v['x_errors'] for v in result.values())))
