"""Verify exact X counts by full evaluation set, seed and replay mode.

    python examples/check_limits.py sweep batch trace.npz --method candidate
    python examples/check_limits.py audit report.json trace.npz old.json new.json

Each selected method and seed must meet the limit independently in both
modes. A paired audit gates only the candidate. Use --limit 0 for zero
tolerance. Exit 0 means accepted, 1 means over the limit, and 2 means
missing or inconsistent evidence. Input files are never modified.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

from portswitch_sr.audit import compare_x
from portswitch_sr.physics import Trace, _scores, model_cost, predict, recursive_predictions
from portswitch_sr.sweep import _folds, _settings, _subset, _summarize

MODES = ('one_step', 'feedback')


def require(condition, description):
    if not condition:
        raise ValueError(description)


def unique_keys(items):
    result = dict(items)
    require(len(result) == len(items), "Duplicate JSON key")
    return result


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def match(value, expected, field):
    # bool and float must not silently compare equal to integer counts.
    require(canonical(value) == canonical(expected), f"Inconsistent {field}")


class Inputs:
    def __init__(self):
        self.hashes = {}

    def blob(self, key, path):
        raw = path.read_bytes()
        self.hashes[key] = sha256(raw).hexdigest()
        return raw

    def load(self, key, path):
        value = json.loads(self.blob(key, path), object_pairs_hook=unique_keys)
        require(isinstance(value, dict), f"Expected object in {key}")
        canonical(value)
        return value


def predictions(model, data):
    require(model['inputs'] == data.names and model['channels'] == data.channels,
            "Trace and model schemas differ")
    return predict(model, data.X), recursive_predictions(model, data)


def entry(method, seed, mode, counts, selected, limit):
    errors = counts['x_errors']
    require(counts['labels'] > 0 and errors == counts['false_on'] + counts['false_off'],
            "Incomplete X counts")
    status = 'zero' if not errors else ('within_limit' if errors <= limit else 'over_limit')
    return dict(method=method, seed=seed, mode=mode, selected=selected,
                status=status, **counts)


def audit(args, files, data):
    saved = files.load('audit', args.report)
    pair = [files.load(k, getattr(args, k)) for k in ('baseline', 'candidate')]
    old, new = [predictions(m, data) for m in pair]
    records = []
    for mode, a, b in zip(MODES, old, new):
        report = compare_x(data.y, a, b, data.channels, data.group)
        match(saved[mode], report, f"audit {mode}")
        for key, model, output in zip(('baseline', 'candidate'), pair, (a, b)):
            counts = compare_x(data.y, a, output, data.channels, data.group)
            seed = model.get('search', {}).get('seed')
            records.append(entry(key, seed, mode, counts, key == 'candidate', args.limit))
    failed = any(saved[m]['x_errors'] for m in MODES)
    match(saved['x_status'], 'nonzero' if failed else 'zero_on_supplied_traces', 'audit status')
    return records


def absolute(row):
    keep = ('labels', 'x_errors', 'false_on', 'false_off')
    clean = {k: row[k] for k in keep}
    for field in ('by_channel', 'by_group'):
        if field in row:
            clean[field] = {k: absolute(v) for k, v in row[field].items()}
    return clean


def sweep(args, files, data):
    folder = args.batch
    manifest = files.load('manifest', folder/'manifest.json')
    summary = files.load('summary', folder/'summary.json')
    match(manifest['train_sha256'], files.hashes['trace'], 'trace hash')
    match(manifest['labels'], int(data.y.size), 'trace size')
    plan = manifest['plan']
    methods, seeds = _settings(data, plan)
    selected = set(args.method or methods)
    require(selected <= set(methods), "Unknown method")
    folds = _folds(data, plan.get('families'))
    match(manifest['folds'], folds, 'planned coverage')
    jobs = len(seeds) * len(methods) * len(folds)
    match(manifest['jobs'], jobs, 'job count')
    match(summary['failures'], [], 'failed jobs')
    require(len(summary['results']) == jobs, "Incomplete results")
    observed, records = [], []
    for method, config in methods.items():
        for seed in seeds:
            outputs = [np.full(data.y.shape, -1, dtype=np.int8) for _ in MODES]
            for index, groups in enumerate(folds):
                job = f'{method}-{seed}-{index}'
                def load(name):
                    key = f'{job}/{name}.json'
                    return files.load(key, folder/key)

                start = load('start')
                expected = dict(name=method, seed=seed, fold=index)
                match({k: start[k] for k in expected}, expected, f'{job} start')
                match(start['validation_groups'], groups, f'{job} validation groups')
                match(start['config'], config, f'{job} settings')
                model = load('model')
                if 'seed' in model.get('search', {}):
                    match(model['search']['seed'], seed, f'{job} model seed')
                result = load('result')
                require(bool(load('archive')), f'{job} empty archive')
                expected.update(groups=groups, model_sha256=files.hashes[f'{job}/model.json'],
                                nodes=model_cost(model))
                match({k: result[k] for k in expected}, expected, f'{job} identity or model')
                mask = np.isin(data.group, groups)
                part = _subset(data, mask)
                replayed = predictions(model, part)
                key = f'{job}/prediction.npy'
                stored = np.load(BytesIO(files.blob(key, folder/key)), allow_pickle=False)
                require(isinstance(stored, np.ndarray) and stored.dtype == replayed[0].dtype
                        and np.array_equal(stored, replayed[0]), f'{job} prediction mismatch')
                for mode, dest, pred in zip(MODES, outputs, replayed):
                    match(result[mode], _scores(part, pred), f'{job} {mode}')
                    dest[mask] = pred
                observed.append(result)
            for mode, pred in zip(MODES, outputs):
                # compare_x rejects unassigned slots and reconstructs every group/channel.
                counts = compare_x(data.y, pred, pred, data.channels, data.group)
                records.append(entry(method, seed, mode, absolute(counts),
                                     method in selected, args.limit))
    observed.sort(key=lambda r: (r['name'], r['seed'], r['fold']))
    match(summary['results'], observed, 'summary results')
    match(summary['methods'], _summarize(observed, methods, seeds, folds), 'method summary')
    return records


def evaluate(args):
    require(type(args.limit) is int and args.limit >= 0, "Expected nonnegative limit")
    files = Inputs()
    data = Trace.read(BytesIO(files.blob('trace', args.trace)))
    require(len(data.group) and np.isfinite(data.X).all(), "Empty or invalid trace")
    starts = np.r_[True, data.group[1:] != data.group[:-1]]
    require(int(starts.sum()) == len(np.unique(data.group)), "Noncontiguous groups")
    records = (sweep if args.kind == 'sweep' else audit)(args, files, data)
    selected = [r for r in records if r['selected']]
    require(selected and all(r['labels'] == data.y.size for r in records), "Missing coverage")
    return dict(kind=args.kind, limit=args.limit, accepted=all(
        r['status'] != 'over_limit' for r in selected), records=records, sha256=files.hashes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='kind', required=True)
    for kind, paths in [('sweep', ('batch', 'trace')),
                        ('audit', ('report', 'trace', 'baseline', 'candidate'))]:
        command = sub.add_parser(kind)
        for name in paths:
            command.add_argument(name, type=Path)
        command.add_argument('--limit', type=int, default=9)
        command.add_argument('--out', type=Path)
        if kind == 'sweep':
            command.add_argument('--method', action='append', help='Gate only these methods')
    args = parser.parse_args(argv)
    try:
        result = evaluate(args)
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.out:
            with args.out.open('x', encoding='utf8') as stream:
                stream.write(text + '\n')
        print(text)
        return 0 if result['accepted'] else 1
    except Exception as exc:
        print(f"Invalid or incomplete evidence: {exc}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
