"""Paired search experiments. Each spawned process owns a single-threaded Julia runtime."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import tempfile
import time
import traceback

import numpy as np
from .physics import Trace, model_cost, predict, recursive_replay, replay, terminals
from .search import fit, permute


def _stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _write(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _subset(data, mask):
    return Trace(data.X[mask], data.names, data.y[mask], data.channels, data.group[mask],
                 None if data.time is None else data.time[mask])


def _folds(data, families):
    ids = data.group
    if (ids.dtype.kind not in 'iufU' or (ids.dtype.kind == 'f' and not np.isfinite(ids).all())):
        raise ValueError('Expected finite numeric or Unicode group identifiers')
    groups = np.unique(data.group).tolist()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    if len(starts) != len(groups) + 1 or np.any(np.diff(starts) < 2):
        raise ValueError('Each group must be one contiguous trajectory of at least two rows')
    if families is None:
        families = [[g] for g in groups]
    if not isinstance(families, list) or any(not isinstance(fold, list) for fold in families):
        raise ValueError('families must be a list of lists of group ids')
    flat = [g for fold in families for g in fold]
    if (len(families) < 2 or not all(families) or len(flat) != len(groups)
            or any(type(g) not in (str, int, float) for g in flat)
            or set(flat) != set(groups)):
        raise ValueError("Each group must appear in exactly one nonempty fold, with at least two folds")
    # Keep the original types for by_group keys, e.g. 1.0 versus 1 in JSON.
    original = {g: g for g in groups}
    return [[original[g] for g in fold] for fold in families]


def _validate_config(data, cfg):
    if 'seed' in cfg or 'verbose' in cfg:
        raise ValueError('Use plan.seeds instead of seed, and omit verbose')
    try:
        inspect.signature(fit).bind(data, **cfg)
    except TypeError as exc:
        raise ValueError(f'Invalid fit options: {exc}') from exc
    for key, lower in dict(iterations=0, steps=0, residual_steps=0, gap=0, width=1,
                           max_depth=8, blocks=1, regression_cost=1, x_min_gain=1,
                           x_tail_steps=0, x_support=2).items():
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < lower):
            raise ValueError(f'{key} must be an integer >= {lower}')
    for key in ('tune', 'voltage_margin', 'edge_sampling', 'diverse', 'x_blocked', 'x_limited', 'x_crossing',
                'x_reconstruct', 'dual_atoms', 'mirror_training'):
        if key in cfg and type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be a boolean')
    if cfg.get('x_limited') and not cfg.get('x_blocked'):
        raise ValueError('x_limited requires x_blocked=true')
    if cfg.get('x_hold', 'off') not in ('off', 'level', 'directional', 'agreement', 'weak', 'weak_limited'):
        raise ValueError('Unknown x_hold mode')
    from .envelope import validate_settings
    validate_settings(cfg.get('x_series_order', 0), cfg.get('x_envelope', 'off'),
                      cfg.get('x_event_support', 4))
    from .commutation import validate_commutation
    validate_commutation(cfg.get('x_band', 'off'), cfg.get('x_decay', 'off'),
                         cfg.get('x_boundary', False))
    from .response import validate_response
    validate_response(cfg.get('x_response', 'off'), cfg.get('x_loop', 'off'),
                      cfg.get('x_leakage', 'off'), cfg.get('x_weak_decay', False),
                      cfg.get('x_rebalance', False), cfg.get('x_open_path', False),
                      cfg.get('x_open_mode', 'base'), cfg.get('x_path_response', 'off'),
                      cfg.get('x_series_trial', 'off'), cfg.get('x_coupled', 'off'))
    from .persistence import release_factor
    release_factor(cfg.get('x_persistence', 'off'))
    from .underflow import validate_underflow
    validate_underflow(cfg.get('x_underflow', 'off'))
    from .drive import validate_drive
    validate_drive(cfg.get('x_drive', 'off'))
    from .diode import validate_diode, validate_crossing
    validate_diode(cfg.get('x_diode', 'off'))
    validate_crossing(cfg.get('crossing_policy', 'default'), cfg.get('x_crossing', False))
    from .balance import validate_rails
    validate_rails(data.names, cfg.get('x_rails'), cfg.get('x_span', 4))
    fraction = cfg.get('fraction', .2)
    if type(fraction) not in (int, float) or not 0 < fraction < 1:
        raise ValueError('fraction must be in (0, 1)')
    params = cfg.get('parameters', {})
    if not isinstance(params, dict):
        raise ValueError('parameters must be an object')
    if type(params.get('state_memory', True)) is not bool:
        raise ValueError('state_memory must be a boolean')
    alpha = params.get('alpha', [1.])
    if not isinstance(alpha, list) or not alpha:
        raise ValueError('alpha must be a nonempty list')
    numbers = [params.get(k, 0) for k in ('ith', 'qmin', 'eps_i', 'eps_u')] + alpha
    if not all(type(v) in (int, float) and math.isfinite(v) for v in numbers):
        raise ValueError('Expected finite numeric terminal parameters')
    transforms = cfg.get('symmetries', [])
    from .mirror import validate_phase
    validate_phase(cfg.get('mirror_phase', 'shared'), cfg.get('mirror_training', False),
                   cfg.get('x_coupled', 'off'))
    from .role_pool import validate_pool
    validate_pool(cfg.get('role_pool', 'off'), transforms)
    from .orbit_prune import validate_pruning
    validate_pruning(cfg.get('prune_roles', 'off'), transforms)
    from .path_pairs import validate_paths
    validate_paths(cfg.get('path_pairs', 'off'), transforms)
    from .port_share import validate_share
    validate_share(cfg.get('port_share', 'off'), cfg.get('role_pool', 'off'), transforms)
    from .port_direction import validate_direction
    validate_direction(cfg.get('port_direction', 'off'), cfg.get('role_pool', 'off'), transforms)
    from .vi_order import validate_vi
    validate_vi(cfg.get('vi_order', 'off'), cfg.get('role_pool', 'off'), transforms)
    from .link_modes import validate_link
    validate_link(cfg.get('link_modes', 'off'), cfg.get('role_pool', 'off'), transforms)
    from .zero_guard import validate_zero
    validate_zero(cfg.get('zero_guard', 'off'), cfg.get('x_underflow', 'off'))
    from .quant_roles import validate_quant
    validate_quant(cfg.get('quant_roles', 'off'), transforms, cfg.get('x_underflow', 'off'),
                   params.get('eps_i', 0.))
    from .rates import validate_rates
    validate_rates(cfg.get('relative_rates', 'off'), transforms)
    if not isinstance(transforms, list):
        raise ValueError('symmetries must be an array')
    try:
        list(terminals(data.names, len(data.channels), **params))
        for spec in transforms:
            if (not isinstance(spec, dict) or set(spec) - {'channels', 'ports', 'reverse'}
                    or not isinstance(spec.get('channels'), list)
                    or any(type(n) is not int for n in spec['channels'])
                    or not isinstance(spec.get('ports', {}), dict)
                    or not all(isinstance(v, str) for v in spec.get('ports', {}).values())):
                raise ValueError('Invalid channel or port permutation')
            permute(data.names, spec, len(data.channels))
        if cfg.get('mirror_training'):
            from .mirror import reversal
            reversal(data.names, data.channels, transforms)
    except (TypeError, IndexError) as exc:
        raise ValueError(f'Invalid terminals or symmetries: {exc}') from exc


def _settings(data, plan):
    if not isinstance(plan, dict) or set(plan) - {'seeds', 'common', 'methods', 'families'}:
        raise ValueError('Expected a plan object with seeds, methods, optional common and families')
    seeds, methods, common = plan.get('seeds'), plan.get('methods'), plan.get('common', {})
    if (not isinstance(seeds, list) or not seeds
            or not all(type(s) is int and 0 <= s < 2**31 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Supply a nonempty list of unique nonnegative 31-bit seeds')
    if not isinstance(methods, dict) or not methods or not isinstance(common, dict):
        raise ValueError('Expected a nonempty methods object and optional common object')
    configs = {}
    for name, options in methods.items():
        if not isinstance(name, str) or not re.fullmatch('[A-Za-z0-9_-]+', name):
            raise ValueError('Use letters, digits, underscores or dashes in method ids')
        if not isinstance(options, dict):
            raise ValueError(f'Expected a settings object for {name}')
        configs[name] = {**common, **options}
        _validate_config(data, configs[name])
    if len({k.casefold() for k in configs}) != len(configs):
        raise ValueError('Method ids must be distinct on case-insensitive file systems')
    return configs, seeds


def _init_worker(root, train, digest):
    global _data
    folder = root / ('process-' + str(os.getpid()))
    folder.mkdir(exist_ok=False)
    os.chdir(folder)
    for name in ('TEMP','TMP','TMPDIR'):
        os.environ[name] = str(folder)
    tempfile.tempdir = str(folder)
    if hashlib.sha256(train.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Training input changed after planning')
    _data = Trace.read(train)


def _trial(dest, name, seed, fold, groups, cfg):
    start = time.perf_counter()
    dest.mkdir()
    _write(dest/'start.json',dict(time=_stamp(),pid=os.getpid(),name=name,seed=seed,
                                  fold=fold,validation_groups=groups,config=cfg))
    held = np.isin(_data.group, groups)
    train = _subset(_data, ~held)
    model, archive = fit(train, seed=seed, **cfg)
    _write(dest/'model.json',model)
    _write(dest/'archive.json',archive)
    validation = _subset(_data, held)
    step = replay(model, validation)
    feedback = recursive_replay(model, validation)
    pred = predict(model, validation.X)
    np.save(dest/'prediction.npy',pred,allow_pickle=False)
    result = dict(name=name,seed=seed,fold=fold,groups=groups,
                  nodes=model_cost(model),one_step=step,feedback=feedback,
                  elapsed_s=time.perf_counter()-start,finished=_stamp(),pid=os.getpid(),
                  model_sha256=hashlib.sha256((dest/'model.json').read_bytes()).hexdigest())
    _write(dest/'result.json',result)
    return result


def _check_scores(scores, expected):
    """Check every group, not just a rounded accuracy or a pooled count."""
    groups = scores['by_group']
    if set(groups) != set(expected):
        raise ValueError('Validation groups differ from the planned fold')
    for score, labels in [(scores, sum(expected.values()))] + [
            (groups[key], n) for key, n in expected.items()]:
        if (score['labels'] != labels or labels < 1
                or type(score['x_errors']) is not int or type(score['s_errors']) is not int
                or not 0 <= score['x_errors'] <= score['s_errors'] <= labels):
            raise ValueError('Missing, inconsistent or out-of-range validation counts')
    for key in ('x_errors', 's_errors'):
        if scores[key] != sum(group[key] for group in groups.values()):
            raise ValueError('Validation totals disagree with per-group counts')


def _summarize(results, methods, seeds, folds):
    """Use the exact seed/fold grid for coverage. Never select different runs for X and S."""
    summaries = []
    planned = {(seed, fold) for seed in seeds for fold in range(len(folds))}
    for name in methods:
        rows = [r for r in results if r['name'] == name]
        observed = {(r['seed'], r['fold']) for r in rows}
        complete = len(rows) == len(planned) and observed == planned
        row = dict(name=name, runs=len(rows), total=len(planned), complete=complete,
                   labels=sum(r['one_step']['labels'] for r in rows),
                   mean_nodes=sum(r['nodes'] for r in rows) / len(rows) if rows else None)
        for mode in ('one_step', 'feedback'):
            for metric in ('x_errors', 's_errors'):
                row[f'{mode}_{metric}'] = sum(r[mode][metric] for r in rows) if rows else None
        row['worst_group_x_errors'] = max(
            (group['x_errors'] for r in rows for mode in ('one_step', 'feedback')
             for group in r[mode]['by_group'].values()), default=None)
        counts = (row['one_step_x_errors'], row['feedback_x_errors'], row['worst_group_x_errors'])
        if any(counts):
            row['x_status'] = 'nonzero'
        elif complete and counts == (0, 0, 0):
            row['x_status'] = 'zero_on_measured_cv'
        else:
            row['x_status'] = 'incomplete'
        summaries.append(row)

    def rank(row):
        if not row['complete'] or row['x_status'] == 'incomplete':
            return (2, row['name'])
        if row['x_status'] == 'zero_on_measured_cv':
            return (0, row['feedback_s_errors'], row['one_step_s_errors'], row['mean_nodes'], row['name'])
        return (1, row['one_step_x_errors'] + row['feedback_x_errors'],
                row['worst_group_x_errors'], row['feedback_x_errors'], row['name'])

    return sorted(summaries, key=rank)


def run(train, plan, out, workers):
    """Fit each method on every complement of whole validation groups, using paired seeds."""
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be positive')
    train, out = Path(train).resolve(), Path(out).resolve()
    digest = hashlib.sha256(train.read_bytes()).hexdigest()
    data = Trace.read(train)
    methods, seeds = _settings(data, plan)
    families = _folds(data, plan.get('families'))
    ids, counts = np.unique(data.group, return_counts=True)
    by_id = {g.item(): (str(g), int(n)*len(data.channels)) for g, n in zip(ids, counts)}
    expected = [dict(by_id[g] for g in fold) for fold in families]
    jobs = [(out/f'{name}-{seed}-{fold}', name, seed, fold, groups, cfg)
            for seed in seeds for name, cfg in methods.items() for fold, groups in enumerate(families)]
    workers = min(workers, len(jobs))
    if os.name == 'nt' and workers > 61:
        raise ValueError('Windows supports at most 61 worker processes')
    out.mkdir(parents=True,exist_ok=False)
    _write(out/'manifest.json',dict(started=_stamp(),plan=plan,workers=workers,folds=families,
            train_sha256=digest,labels=int(data.y.size),jobs=len(jobs),numpy=np.__version__,
            code={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}))
    del data
    env = dict.fromkeys(['JULIA_NUM_THREADS','PYTHON_JULIACALL_THREADS','OPENBLAS_NUM_THREADS',
                         'OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'],'1')
    env['PYTHONHASHSEED']='0'
    previous = {k:os.environ.get(k) for k in env}
    results, failures = [], []
    try:
        os.environ.update(env)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                initializer=_init_worker, initargs=(out,train,digest)) as pool:
            pending = {pool.submit(_trial,*job):job for job in jobs}
            for i,f in enumerate(as_completed(pending),1):
                job, name, seed, fold, groups, _ = pending[f]
                try:
                    result = f.result()
                    if (result['name'], result['seed'], result['fold'], result['groups']) != (
                            name, seed, fold, groups):
                        raise ValueError('Unexpected trial identity')
                    for mode in ('one_step', 'feedback'):
                        _check_scores(result[mode], expected[fold])
                    step, fb = result['one_step'], result['feedback']
                    print(f"{i}/{len(jobs)} {job.name} one-step/feedback "
                          f"X errors {step['x_errors']}/{fb['x_errors']} "
                          f"S errors {step['s_errors']}/{fb['s_errors']}", flush=True)
                    results.append(result)
                except Exception:
                    failures.append(job.name)
                    (out/(job.name+'.error.txt')).write_text(traceback.format_exc(),encoding='utf8')
                    print(f'{i}/{len(jobs)} {job.name} failed',flush=True)
    finally:
        for k,v in previous.items():
            if v is None:
                os.environ.pop(k,None)
            else:
                os.environ[k] = v
    results.sort(key=lambda x:(x['name'],x['seed'],x['fold']))
    summaries = _summarize(results, methods, seeds, families)
    _write(out/'summary.json', dict(finished=_stamp(), methods=summaries, results=results,
                                    failures=failures))
    print('Grouped CV only. Zero errors on measured groups do not establish deployment readiness.')
    for row in summaries:
        if not row['runs']:
            print(f"{row['name']} X incomplete (0/{row['total']}) no measured counts")
            continue
        print(f"{row['name']} X {row['x_status']} ({row['runs']}/{row['total']}) "
              f"one-step/feedback X {row['one_step_x_errors']}/{row['feedback_x_errors']} "
              f"S {row['one_step_s_errors']}/{row['feedback_s_errors']}")
    if failures:
        raise RuntimeError(f'{len(failures)} jobs failed, inspect *.error.txt before comparison')
    return results
