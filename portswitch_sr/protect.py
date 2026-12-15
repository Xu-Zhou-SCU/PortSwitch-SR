"""Conservative selection between two trained models on development labels only."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .audit import compare_x
from .physics import Trace, _scores, predict, recursive_predictions
from .sweep import _write


def _replays(model, data):
    if model['inputs'] != data.names or model['channels'] != data.channels:
        raise ValueError("Model and development schema differ")
    results = dict(one_step=predict(model, data.X), feedback=recursive_predictions(model, data))
    for pred in results.values():
        if _scores(data, pred)['gate_violations']:
            raise ValueError("Gate-disabled transistor conduction")
    return results


def protect(baseline, candidate, data):
    """Select whole rules, then reject the assembly on any new X error.

    All supplied labels participate in selection. Never pass a final test set.
    """
    for model in (baseline, candidate):
        if (model.get('format') != 'portswitch-sr/1' or
                model.get('state_codes') != {'off': 0, 'diode': 1, 'igbt': 2}):
            raise ValueError("Expected a PortSwitch-SR model with the standard state codes")
    old, new = _replays(baseline, data), _replays(candidate, data)

    def audit(outputs):
        return {mode: compare_x(data.y, old[mode], out, data.channels, data.group)
                for mode, out in outputs.items()}

    proposal = audit(new)
    selected = []
    for name in data.channels:
        counts = [score['by_channel'][name] for score in proposal.values()]
        if any(c['fixed'] for c in counts) and not any(c['regressed'] for c in counts):
            selected.append(name)
    # A different path on one channel may affect others through state feedback.
    # Always replay the joint system before accepting a mixed set of rules.
    rules = [candidate['rules'][j] if name in selected else baseline['rules'][j]
             for j, name in enumerate(data.channels)]
    combined = {k: baseline[k] for k in ('format', 'state_codes', 'inputs', 'channels')}
    combined['rules'] = rules
    trial = audit(_replays(combined, data))
    accept = (any(row['fixed'] for row in trial.values())
              and not any(row['regressed'] for row in trial.values()))
    if not accept:
        combined['rules'] = list(baseline['rules'])
    combined['selection'] = dict(scope='development', candidate_channels=selected if accept else [])
    final = trial if accept else audit(old)
    return combined, dict(proposed=proposal, attempted_channels=selected, assembly=trial,
                          accepted=accept, final=final, scope='development',
                          x_status='nonzero' if any(r['x_errors'] for r in final.values())
                          else 'zero_on_selection_data')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('development', type=Path, help='Development NPZ. All labels are used for selection.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--require-zero-x', action='store_true')
    args = parser.parse_args(argv)
    blobs = {name: getattr(args, name).read_bytes() for name in ('baseline', 'candidate', 'development')}
    model, result = protect(json.loads(blobs['baseline']), json.loads(blobs['candidate']),
                            Trace.read(io.BytesIO(blobs['development'])))
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
    model['selection']['sha256'] = hashes
    args.out.mkdir(parents=True, exist_ok=False)
    target = args.out / 'model.json'
    _write(target, model)
    result['sha256'] = dict(**hashes, model=hashlib.sha256(target.read_bytes()).hexdigest())
    _write(args.out / 'selection.json', result)
    for mode, stats in result['final'].items():
        print(f"{mode} development X errors {stats['x_errors']}, "
              f"fixed {stats['fixed']}, regressed {stats['regressed']}")
    if args.require_zero_x and result['x_status'] == 'nonzero':
        parser.exit(1, 'X constraint unmet on development labels.\n')


if __name__ == '__main__':
    main()
