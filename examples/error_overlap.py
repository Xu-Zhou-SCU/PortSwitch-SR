"""Compare two fixed rulesets on one trace. Write local event rows and counts."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from portswitch_sr.audit import compare_x
from portswitch_sr.physics import Trace, predict, recursive_predictions


def overlap(truth, reference, trial, channels, groups):
    """Classify errors at the same device and time, keeping X and S separate."""
    report = compare_x(truth, reference, trial, channels, groups)
    y, a, b = map(np.asarray, (truth, reference, trial))
    x_ref = (y > 0) != (a > 0)
    x_trial = (y > 0) != (b > 0)
    shared = x_ref & x_trial
    report.update(shared_false_on=int((shared & (y == 0)).sum()),
                  shared_false_off=int((shared & (y > 0)).sum()),
                  trial_only_on=int((~x_ref & x_trial & (y == 0)).sum()),
                  trial_only_off=int((~x_ref & x_trial & (y > 0)).sum()),
                  shared_x=int(shared.sum()),
                  reference_s=int((a != y).sum()), trial_s=int((b != y).sum()),
                  trial_only_s=int(((a == y) & (b != y)).sum()))
    return report


def compare_files(trace, control, candidate, output):
    inputs = [Path(p).read_bytes() for p in (trace, control, candidate)]
    data = Trace.read(io.BytesIO(inputs[0]))
    models = [json.loads(raw) for raw in inputs[1:]]
    for model in models:
        if model['inputs'] != data.names or model['channels'] != data.channels:
            raise ValueError('Input or channel order does not match the trace')
    summary = dict(sha256={k: hashlib.sha256(raw).hexdigest()
                           for k, raw in zip(('trace', 'reference', 'trial'), inputs)})
    pairs = {}
    for mode, fn in [('one_step', lambda m: predict(m, data.X)),
                     ('feedback', lambda m: recursive_predictions(m, data))]:
        a, b = pairs[mode] = [fn(model) for model in models]
        summary[mode] = overlap(data.y, a, b, data.channels, data.group)

    output.mkdir(parents=True, exist_ok=False)
    with (output / 'events.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['mode', 'row_1_based', 'group', 'time_s', 'channel',
                         'truth', 'reference', 'trial', 'reference_x_wrong', 'trial_x_wrong'])
        for mode, (a, b) in pairs.items():
            for i, j in zip(*np.nonzero((data.y != a) | (data.y != b))):
                y = data.y[i, j]
                writer.writerow([mode, i+1, data.group[i], '' if data.time is None else data.time[i],
                                 data.channels[j], y, a[i, j], b[i, j],
                                 int((a[i, j] > 0) != (y > 0)), int((b[i, j] > 0) != (y > 0))])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), 'utf8')
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ('trace', 'reference', 'trial', 'output'):
        cli.add_argument(item, type=Path)
    args = cli.parse_args()
    result = compare_files(args.trace, args.reference, args.trial, args.output)
    for key in ('one_step', 'feedback'):
        row = result[key]
        print(key, 'X errors', row['x_errors'], 'shared', row['shared_x'],
              'trial only', row['regressed'], 'reference only', row['fixed'])
