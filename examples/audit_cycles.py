"""Check a coupled sweep fold with an optional numerical cycle resolver.

Read a complete development pack and a sweep trial directory. Use the other
folds only to align the independent line sensors. Save a self-contained
calibration, provenance and paired counts for the excluded trajectories.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np

from portswitch_sr import cycles
from portswitch_sr.audit import compare_x
from portswitch_sr.physics import Trace, predict, recursive_predictions
from portswitch_sr.sweep import _folds, _subset


def load_fold(trace, trial):
    files = dict(trace=Path(trace), manifest=trial.parent/'manifest.json',
                 model=trial/'model.json', archive=trial/'archive.json',
                 result=trial/'result.json')
    raw = {k: p.read_bytes() for k, p in files.items()}
    hashes = {k: sha256(blob).hexdigest() for k, blob in raw.items()}
    manifest, result = (json.loads(raw[k]) for k in ('manifest', 'result'))
    if hashes['trace'] != manifest['train_sha256'] or hashes['model'] != result['model_sha256']:
        raise ValueError("Development data or fitted model has changed")
    data = Trace.read(BytesIO(raw['trace']))
    folds = _folds(data, manifest['folds'])
    k = result['fold']
    if type(k) is not int or not 0 <= k < len(folds) or result['groups'] != folds[k]:
        raise ValueError("Inconsistent sweep fold")
    mask = np.isin(data.group, folds[k])
    train, held = _subset(data, ~mask), _subset(data, mask)
    model, archive = (json.loads(raw[name]) for name in ('model', 'archive'))
    fitted = archive.get('coupled', {}).get('calibration', {}).get('groups', [])
    if (model['channels'] != data.channels or model['inputs'] != data.names
            or model.get('stages') != 4 or set(fitted) != set(train.group)
            or model['search'].get('x_underflow', 'off') !=
            archive.get('underflow', {}).get('mode', 'off')):
        raise ValueError("Expected a matching four-trial calibration on the other folds")
    return model, cycles.calibrate(archive, train), held, hashes


def round_history(data, storage):
    """Round historical electrical measurements only, using decimal ties to even."""
    if storage == 'nominal':
        return data
    if storage not in ('binary16', 'sig3'):
        raise ValueError("Unknown storage condition")
    x = data.X.copy()
    for j, name in enumerate(data.names):
        if re.fullmatch(r'(vce\d+|ice\d+|io\d*|udc)_prev\d*', name):
            values = x[:, j]
            if storage == 'binary16':
                values[:] = values.astype(np.float16)
            else:
                values[:] = np.fromiter((format(v, '.3g') for v in values), dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite measurement after storage")
    return replace(data, X=x)


def audit(model, params, held):
    new = cycles.predict_pair(params, held)
    report = dict(input_sha256=sha256(held.X.astype('<f8').tobytes()).hexdigest())
    for i, mode in enumerate(('one_step', 'feedback')):
        old = recursive_predictions(model, held) if i else predict(model, held.X)
        counts = compare_x(held.y, old, new[i], held.channels, held.group)
        counts.update(s_errors=int((held.y != new[i]).sum()),
                      baseline_sha256=sha256(old.astype('i1').tobytes()).hexdigest(),
                      prediction_sha256=sha256(new[i].tobytes()).hexdigest())
        report[mode] = counts
    report['candidate_zero_on_measured_x'] = all(
        report[m]['x_errors'] == 0 for m in ('one_step', 'feedback'))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('development', type=Path)
    p.add_argument('trial', type=Path)
    p.add_argument('--storage', choices=['nominal', 'binary16', 'sig3'], default='nominal')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--require-zero-x', action='store_true')
    args = p.parse_args()
    model, params, held, hashes = load_fold(args.development, args.trial)
    report = audit(model, params, round_history(held, args.storage))
    report.update(calibration=params, source_sha256=hashes, storage=args.storage)
    with args.out.open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for mode in ('one_step', 'feedback'):
        row = report[mode]
        print(mode, 'X errors', row['x_errors'], 'fixed', row['fixed'], 'new', row['regressed'])
    if args.require_zero_x and not report['candidate_zero_on_measured_x']:
        p.exit(1, "Cycle replay failed the measured X constraint.\n")


if __name__ == '__main__':
    main()
