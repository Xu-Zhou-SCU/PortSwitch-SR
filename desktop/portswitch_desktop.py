"""PortSwitch-SR desktop. Tkinter, NumPy and the existing package only."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

if not getattr(sys, 'frozen', False):
    source = Path(__file__).resolve().parents[1]
    if (source / 'portswitch_sr').is_dir():
        sys.path.insert(0, str(source))

from portswitch_sr import __version__
from portswitch_sr.audit import _group_rows
from portswitch_sr.csvio import prepare
from portswitch_sr.export import _graph, export
from portswitch_sr.physics import Trace, predict, recursive_predictions
from portswitch_sr.search import fit
from portswitch_sr.compact import compact_export
from portswitch_sr.simplify import simplify
from portswitch_sr.symmetry_audit import audit_symmetry
from portswitch_sr.symmetry_report import write_report


MODES = {'one_step': '单步预测', 'feedback': '状态递推'}
LEVELS = {'zero': '零错', 'tolerance': '容差', 'over_limit': '超限', 'pending': '待核'}
LANGUAGES = {'Python': 'model.py', 'C99': 'model.c', 'C++11': 'model.cpp', 'Fortran': 'model.f90'}
DISCLAIMER = '仅反映本次导入轨迹。状态递推仍使用录波电气量，不代表闭环仿真或正式验收。'


def status(errors, complete=True):
    if not complete or type(errors) is not int or errors < 0:
        return 'pending'
    return 'zero' if errors == 0 else 'tolerance' if errors < 10 else 'over_limit'


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def load_model(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('模型 JSON 含重复字段。')
        return obj
    model = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique)
    if not isinstance(model, dict) or model.get('format') not in ('portswitch-sr/1', 'portswitch-sr/2'):
        raise ValueError('请选择 PortSwitch-SR 的 model.json 规则文件。')
    _graph(model)
    return model


def load_trace(paths):
    paths = tuple(Path(path) for path in paths)
    if len(paths) == 1 and paths[0].suffix.lower() == '.npz':
        data = Trace.read(paths[0])
    elif paths and all(p.suffix.lower() == '.csv' for p in paths):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/'trace.npz'
            prepare(paths, archive)
            data = Trace.read(archive)
    else:
        raise ValueError('请选择一个 NPZ 文件，或一组使用相同列名和时间步长的 CSV 文件。')
    for _, ids in _group_rows(data.group, len(data.X)):
        if ids[-1]-ids[0]+1 != len(ids):
            raise ValueError('每组轨迹的行必须连续。')
    return data


def fit_model(data, folder):
    model, archive = fit(data, iterations=0, steps=4, width=6, tune=False)
    write_json(folder/'model.json', model)
    write_json(folder/'archive.json', archive)
    return model


def fit_options(name, kind):
    """Only read search settings. No fitted expressions or evaluation input."""
    if name not in BUNDLES or name in EXPERIMENTS or kind not in ('ports', 'research', 'bus', 'series', 'slew', 'complement'):
        raise ValueError('请选择四种标准拓扑之一和有效的拟合方式。')
    root = Path(sys._MEIPASS) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[1]
    prefix, method = ('series_current', 'joint') if kind == 'research' else ('support36', 'share')
    plan = json.loads((root/'examples'/f'{prefix}_{name.lower()}.json').read_bytes())
    options = {**plan['common'], **plan['methods'][method], 'seed': 97}
    if kind != 'research':
        options['iterations'] = 0
    if kind in ('bus', 'series', 'slew', 'complement'):
        if len(options.get('x_rails') or []) != 2:
            raise ValueError('母线、对偶、端口增量与互补门极试验需要两路直流母线电压。')
        options['x_decay'] = 'bus_guard'
    if kind == 'series':
        options['path_pairs'] = 'series_rails'
    if kind == 'slew':
        options['path_pairs'] = 'series_port'
    if kind == 'complement':
        options['path_pairs'] = 'held_port'
    return options


def trace_digest(data):
    """Bind the actual training arrays, including signed zeros and column order."""
    h = hashlib.sha256()
    for a in (data.X, data.names, data.channels, data.group, data.y, data.time):
        if a is None:
            h.update(b'none')
            continue
        a = np.ascontiguousarray(a)
        h.update(json.dumps([a.dtype.str, a.shape]).encode('ascii'))
        h.update(a.tobytes())
    return h.hexdigest()


def fit_external(data, options, folder, python):
    """Run only the supplied trainer with a user-selected local PySR runtime."""
    if not python or not Path(python).is_absolute() or not Path(python).is_file():
        raise ValueError('此配置需要指定已安装 PySR 的可信 Python 解释器绝对路径。')
    frozen = getattr(sys, 'frozen', False)
    package = Path(sys._MEIPASS)/'trainer.zip' if frozen else Path(__file__).resolve().parents[1]
    if not package.exists():
        raise FileNotFoundError('缺少随附的搜索引擎。')
    # Use the caller's installed numerical runtime. Keep the unpacked desktop
    # libraries out of DLL resolution in the child process.
    worker = """
import sys, os, json
if sys.platform == 'win32':
    import ctypes
    ctypes.windll.kernel32.SetDllDirectoryW(None)
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from portswitch_sr.physics import Trace
from portswitch_sr.search import fit
from portswitch_sr import __version__
if __version__ != sys.argv[2]:
    raise RuntimeError('Trainer version mismatch')
options = json.loads(Path('settings.json').read_bytes())
model, archive = fit(Trace.read('train.npz'), verbose=True, **options)
for key, value in [('model', model), ('archive', archive)]:
    with open(key + '.json', 'x', encoding='utf8') as f:
        json.dump(value, f, allow_nan=False)
"""
    env = dict(os.environ, PYTHON_JULIAPKG_OFFLINE='yes', JULIA_PKG_OFFLINE='true',
               JULIA_NUM_THREADS='1', PYTHON_JULIACALL_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    if frozen:
        env['PATH'] = os.pathsep.join(p for p in env.get('PATH', '').split(os.pathsep)
                                      if not p.lower().startswith(str(sys._MEIPASS).lower()))
    with tempfile.TemporaryDirectory() as work:
        scratch = Path(work)
        np.savez(scratch/'train.npz', X=data.X, names=data.names, channels=data.channels,
                 y=np.where(data.y == 2, 1, -data.y), group=data.group, time=data.time)
        write_json(scratch/'settings.json', options)
        with (folder/'search.log').open('xb') as log:
            rc = subprocess.run([str(python), '-I', '-B', '-u', '-X', 'utf8', '-c',
                                 worker, str(package), __version__], cwd=work, env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).returncode
        if rc:
            raise RuntimeError(f'研究拟合未完成，请检查 PySR 和 Julia 环境。详见 {folder / "search.log"}')
        return load_model(scratch/'model.json'), json.loads((scratch/'archive.json').read_bytes())


def fit_profile(data, folder, name, kind, python=None):
    options = fit_options(name, kind)
    check_schema(bundled(name), data)
    if not check_step(data, name):
        raise ValueError('按拓扑拟合需要保留时间戳。')
    digest = trace_digest(data)
    if options['iterations']:
        model, archive = fit_external(data, options, folder, python)
    else:
        if python is not None:
            raise ValueError('此配置在程序内运行，无需外部 Python。')
        model, archive = fit(data, **options)
    check_schema(model, data)
    _graph(model)
    applied = json.loads(json.dumps(model['search']))
    if any(applied.get(k) != v for k, v in options.items()):
        raise ValueError('拟合记录与指定配置不一致。')
    profile = dict(name=name, kind=kind, version=__version__, step_us=BUNDLES[name],
                   training_sha256=digest, formal_acceptance=False)
    model['fit_profile'] = profile
    write_json(folder/'archive.json', archive)
    write_json(folder/'model.json', model)
    write_json(folder/'training.json', dict(**profile, options=options, rows=len(data.X),
               groups=len(np.unique(data.group)), model_sha256=hashlib.sha256(
                   (folder/'model.json').read_bytes()).hexdigest()))
    return model


def validate_counts(total):
    n = total['labels']
    if n <= 0 or not 0 <= total['x_errors'] <= total['s_errors'] <= n:
        raise ValueError('完整评估集计数不合法。')
    return n


def error_counts(total):
    if total is None:
        return 'X  —', 'S  —', '判断数  —'
    n = validate_counts(total)
    return f"X  {total['x_errors']:,} 次", f"S  {total['s_errors']:,} 次", f"共 {n:,} 次判断"


def rates(total):
    n = validate_counts(total)
    return {key: (n-total[key+'_errors'])/n for key in ('x', 's')}


def percent(value):
    return '<100%' if value < 1 and round(100*value, 6) == 100 else f'{value:.6%}'


def export_endpoints(root, model, folder, bundle, before):
    """Offer a separate refit only for an unchanged bundled parent."""
    if bundle not in BUNDLES:
        return
    path = root/'endpoints'/(bundle+'.json')
    if not path.is_file() or model != bundled(bundle):
        return
    candidate = load_model(path)
    if (candidate['inputs'] != model['inputs'] or candidate['channels'] != model['channels']
            or candidate['search'] != dict(model['search'], x_envelope='extremes')):
        raise ValueError('端点复训模型与内置规则不匹配。')
    from portswitch_sr.compact import factored_kernel
    graph, code, _ = factored_kernel(simplify(candidate))
    after = sum(node[0] not in ('input', 'literal') for node in _graph(graph)[0])
    if after >= before:
        raise ValueError('端点复训模型未缩小。')
    out = folder/'endpoints'
    out.mkdir()
    write_json(out/'model.json', graph)
    with (out/'model.c').open('x', encoding='ascii', newline='\n') as stream:
        stream.write(code)
    write_json(out/'complexity.json', dict(before=before, after=after, parent=bundle,
               dt_us=BUNDLES[bundle], inputs=graph['inputs'], channels=graph['channels'],
               transfer_supported=False, formal_acceptance=False))
    with (out/'SCOPE.txt').open('x', encoding='utf8') as note:
        note.write(f'{bundle} 端点复训实验，仅限原控制、原精度、{BUNDLES[bundle]} μs。'
                   '浮点临界点可能改变输出。请在独立轨迹中核验。'+DISCLAIMER+'\n')


def export_sources(model, folder, *, bundle=None):
    target = export(model, folder/'export')
    compact = compact_export(model, folder/'compact')
    factored = compact_export(model, folder/'factored', factor=True)
    write_json(folder/'operations.json', dict(original=compact['before'],
               compact=compact['after'], factored=factored['after']))
    # Optional C99 kernel. Keep the three existing exports unchanged.
    if model.get('stages') == 4:
        from portswitch_sr.loop_kernel import loop_kernel
        try:
            code, certificate = loop_kernel(load_model(folder/'compact/model.json'))
        except ValueError:
            # A stage count alone does not establish an exact recurrence.
            pass
        else:
            trial = folder/'loop'
            trial.mkdir()
            with (trial/'model.c').open('x', encoding='ascii', newline='\n') as stream:
                stream.write(code)
            write_json(trial/'certificate.json', certificate)
    if bundle:
        from portswitch_sr.role_report import write_report
        from portswitch_sr.dual_factor import polished_kernel
        from portswitch_sr.export import _graph
        # Additional C kernel only for bundled graphs that actually shrink.
        reduced, code, _ = polished_kernel(simplify(model))
        size = sum(node[0] not in ('input', 'literal') for node in _graph(reduced)[0])
        if size < factored['after']:
            extra = folder/'dual'
            extra.mkdir()
            with (extra/'model.c').open('x', encoding='ascii', newline='\n') as stream:
                stream.write(code)
            write_json(extra/'complexity.json', dict(before=factored['after'], after=size,
                       inputs=model['inputs'], channels=model['channels'], formal_acceptance=False))
            with (extra/'SCOPE.txt').open('x', encoding='utf8') as note:
                note.write(experiment_note(bundle)+DISCLAIMER+'\n')
        root = Path(sys._MEIPASS) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
        export_endpoints(root, model, folder, bundle, factored['after'])
        roles = json.loads((root/'role_maps.json').read_bytes())[EXPERIMENTS.get(bundle, bundle)]
        write_report(folder, load_model(folder/'factored/model.json'), roles, bundle)
        if bundle in EXPERIMENTS:
            for sub in ('', 'export', 'compact', 'factored'):
                with (folder/sub/'SCOPE.txt').open('x', encoding='utf8') as note:
                    note.write(experiment_note(bundle)+'\n')
    # The C generator already emits extern "C" guards for C++.
    with (target/'model.cpp').open('xb') as handle:
        handle.write((target/'model.c').read_bytes())
    return {language: str(Path('export')/file) for language, file in LANGUAGES.items()}


def _counts(y, p):
    if y.shape != p.shape or not y.size or not np.isin(p, (0, 1, 2)).all():
        raise ValueError('预测缺失、状态非法或行数不匹配，结果待核。')
    fp = int(np.count_nonzero((p > 0) & (y == 0)))
    fn = int(np.count_nonzero((p == 0) & (y > 0)))
    return dict(labels=int(y.size), false_on=fp, false_off=fn, x_errors=fp+fn,
                s_errors=int(np.count_nonzero(y != p)))


def check_schema(model, data):
    if model['inputs'] != data.names or model['channels'] != data.channels:
        raise ValueError('模型与轨迹的输入列、输出通道或顺序不一致，请核对同一格式的文件。')


def signed_zero_report(model, data):
    """Count measured history entries as supplied, without inferring lost signs."""
    nodes, _ = _graph(model)
    uses_signbit = any(node[0] == 'signbit' for node in nodes)
    counts = {}
    for j, field in enumerate(data.names):
        if not re.fullmatch(r'(?:ice\d+|io\d*|vce\d+|Udcp\d+|Udcn\d+|udc)_prev\d*', field):
            continue
        x = data.X[:, j]
        zeros = x == 0.0
        negative = int(np.count_nonzero(zeros & np.signbit(x)))
        positive = int(np.count_nonzero(zeros)) - negative
        counts[field] = dict(positive_zero=positive, negative_zero=negative)
    observed = any(r['positive_zero'] or r['negative_zero'] for r in counts.values())
    return dict(uses_signbit=uses_signbit, check_signs=uses_signbit and observed, by_column=counts)


def evaluation_notice(report):
    """Keep all applicable cautions visible in the status area."""
    notes = []
    if report['same_source']:
        notes.append('与训练文件重叠，仅供回放')
    if report['bundled_model'] and not report['step_checked']:
        notes.append('时间戳缺失，步长未核')
    if report.get('gate_conflicts'):
        notes.append('请核对门极和 IGBT 标签')
    if report['signed_zeros']['check_signs']:
        notes.append('请核对电压、电流的正负零')
    return '。'.join(notes) if notes else '双模式评估完成'


def gate_conflicts(data):
    """Report inconsistent IGBT labels without changing the measured targets."""
    conflicts = {}
    for j, channel in enumerate(data.channels):
        key = f'G{j+1}'
        disabled = data.X[:, data.names.index(key)] == 0 if key in data.names else True
        count = int(np.count_nonzero(disabled & (data.y[:, j] == 2)))
        if count:
            conflicts[channel] = count
    return conflicts


def evaluate(model, data, folder, *, demo=False, same_source=False, bundle=None, time_ok=False):
    check_schema(model, data)
    profile = model.get('fit_profile')
    if profile is not None:
        name = profile['name']
        fit_options(name, profile['kind'])
        check_schema(bundled(name), data)
        if not check_step(data, name) or profile['step_us'] != BUNDLES[name]:
            raise ValueError('请提供与拟合模型标称步长一致的时间戳。')
        time_ok = True
        same_source = same_source or profile['training_sha256'] == trace_digest(data)
    report = dict(version=__version__, scope='synthetic_demo' if demo else 'supplied_traces',
                  same_source=bool(same_source), formal_acceptance=False, note=experiment_note(bundle)+DISCLAIMER,
                  bundled_model=bundle, step_checked=time_ok, nominal_step_us=BUNDLES.get(bundle),
                  rows=len(data.X), channels=data.channels, groups=len(np.unique(data.group)))
    if profile is not None:
        report.update(fit_profile=profile, nominal_step_us=BUNDLES[name])
    if bundle or profile is not None:
        conflicts = gate_conflicts(data)
        if conflicts:
            report['gate_conflicts'] = conflicts
            report['note'] += '存在门极关闭或缺失时标为 IGBT 的记录，已保留原标签。请核对通道、极性与时序。'
    results = {}
    model = simplify(model)
    report['graph'] = 'compact'
    report['signed_zeros'] = signed_zero_report(model, data)
    if report['signed_zeros']['check_signs']:
        report['note'] += ('模型使用符号位，电压或电流历史中有零值。请核对原始录波及转换文件是否保留正零和负零。'
                           '仅凭零值计数无法判断符号是否丢失。')
    for mode, infer in [('one_step', lambda: predict(model, data.X)),
                        ('feedback', lambda: recursive_predictions(model, data))]:
        p = infer()
        total = _counts(data.y, p)
        total['x_status'] = status(total['x_errors'])
        total['by_channel'] = {key: _counts(data.y[:, j], p[:, j])
                               for j, key in enumerate(data.channels)}
        total['by_group'] = {}
        for group, ids in _group_rows(data.group, len(data.X)):
            y_group, p_group = data.y[ids], p[ids]
            detail = _counts(y_group, p_group)
            detail['by_channel'] = {name: _counts(y_group[:, j], p_group[:, j])
                                    for j, name in enumerate(data.channels)}
            total['by_group'][group] = detail
        report[mode] = total
        results[mode] = p
    with (folder/'accuracy.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['mode', 'labels', 'false_on', 'false_off', 'x_errors', 's_errors',
                         'x_correct', 's_correct', 'x_accuracy', 's_accuracy', 'x_status'])
        for mode in MODES:
            r = report[mode]
            a = rates(r)
            writer.writerow([mode, r['labels'], r['false_on'], r['false_off'], r['x_errors'],
                             r['s_errors'], r['labels']-r['x_errors'], r['labels']-r['s_errors'],
                             a['x'], a['s'], r['x_status']])
    with (folder/'by_channel.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        fields = ['mode', 'channel', 'labels', 'false_on', 'false_off', 'x_errors', 's_errors']
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for mode in MODES:
            for key, record in report[mode]['by_channel'].items():
                writer.writerow(dict(mode=mode, channel=key, **record))
    def safe_group(value):
        text = str(value)
        return "'"+text if text.lstrip().startswith(('=', '+', '-', '@')) else text

    with (folder/'by_group.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, ['group', *fields])
        writer.writeheader()
        for mode in MODES:
            for group, detail in report[mode]['by_group'].items():
                for channel, counts in detail['by_channel'].items():
                    writer.writerow(dict(group=safe_group(group), mode=mode, channel=channel, **counts))
    with (folder/'errors.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['mode', 'group', 'row_1_based', 'time_s', 'channel', 'truth', 'prediction', 'error'])
        for mode, pred in results.items():
            for i, j in np.argwhere(data.y != pred):
                actual, inferred = data.y[i, j], pred[i, j]
                kind = 'false_on' if not actual else 'false_off' if not inferred else 'path'
                timestamp = data.time[i] if data.time is not None else ''
                writer.writerow([mode, safe_group(data.group[i]), i+1, timestamp, data.channels[j],
                                 actual, inferred, kind])
    with (folder/'predictions.npz').open('xb') as stream:
        times = {} if data.time is None else {'time': data.time}
        np.savez_compressed(stream, channels=data.channels, group=data.group, truth=data.y,
                            **times, **results)
    write_json(folder/'evaluation.json', report)
    return report


def example_csv(path, seed):
    """Synthetic I/O exercise. No project data or case-specific model assets."""
    rng = np.random.default_rng(seed)
    n, rows = 4, 514
    t = np.arange(rows)
    gates = rng.integers(0, 2, (rows, n))
    current = rng.normal(size=(rows, n))
    volts = rng.normal(size=(rows, n))
    states = np.where(gates, 2, (np.roll(current, 1, axis=0) < 0).astype(int))
    states[0] = 2*gates[0]
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time', 'vfvd'] + [f'{stem}{j+1}' for stem in ('G', 'vce', 'ice', 'S')
                                            for j in range(n)])
        for k in t:
            writer.writerow([k*5e-5, .01, *gates[k], *volts[k], *current[k], *states[k]])


def run_demo(folder):
    train, test = folder/'train.csv', folder/'evaluate.csv'
    example_csv(train, 71)
    example_csv(test, 202)
    fit_model(load_trace([train]), folder)
    model = load_model(folder/'model.json')
    data = load_trace([test])
    report = evaluate(model, data, folder, demo=True)
    export_sources(model, folder)
    return model, report


def self_test(folder):
    folder.mkdir(parents=True, exist_ok=False)
    model, report = run_demo(folder)
    # Independent counts for both binary error directions and the two thresholds.
    truth = np.array([0, 1, 2, 0])
    probe = _counts(truth, np.array([2, 0, 1, 0]))
    if probe != dict(labels=4, false_on=1, false_off=1, x_errors=2, s_errors=3):
        raise RuntimeError('误开、漏开检查失败。')
    levels = [status(v) for v in (None, 0, 1, 9, 10)]
    if levels != ['pending', 'zero', 'tolerance', 'tolerance', 'over_limit'] or status(0, False) != 'pending':
        raise RuntimeError('阈值边界检查失败。')
    prepare([folder/'evaluate.csv', folder/'train.csv'], folder/'combined.npz')
    combined = load_trace([folder/'combined.npz'])
    if len(combined.X) != 1024 or len(np.unique(combined.group)) != 2:
        raise RuntimeError('多组轨迹检查失败。')
    if not np.array_equal(predict(model, combined.X)[:512], combined.y[:512]):
        raise RuntimeError('合成单步结果不匹配。')
    for key in MODES:
        r = report[key]
        if r['labels'] != 2048 or r['x_errors'] or r['s_errors'] or len(r['by_channel']) != 4:
            raise RuntimeError('合成演示结果异常。')
    try:
        export_sources(model, folder)
    except FileExistsError:
        pass
    else:
        raise RuntimeError('输出重名保护未生效。')
    files = {name: hashlib.sha256((folder/'export'/name).read_bytes()).hexdigest()
             for name in LANGUAGES.values()}
    write_json(folder/'self_test.json', dict(ok=True, version=__version__, levels=levels,
               export_sha256=files, report=report, count_probe=probe, overwrite_blocked=True))


def create_run(base, name):
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return Path(tempfile.mkdtemp(prefix=f'{stamp}_{name}_', dir=base))


def open_folder(path):
    if sys.platform == 'win32':
        os.startfile(str(path))
    else:
        subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(path)])



BUNDLES = {'TNPC': 5, 'NPC': 10, 'ANPC': 50, 'VSC': 50, 'ANPC-41': 50, 'ANPC-39': 50, 'ANPC-26': 50, 'NPC-890': 10}
EXPERIMENTS = {'ANPC-41': 'ANPC', 'ANPC-39': 'ANPC', 'ANPC-26': 'ANPC', 'NPC-890': 'NPC'}
SCOPE_NOTES = {
    'ANPC': '实验模型仅限原控制与 50 μs。X 等于本拍门极，无法判断无门极续流。禁用于闭锁和死区。',
    'NPC': '实验模型仅限原控制与 10 μs。请使用原精度输入。不支持跨步长迁移或闭环验收。',
}


def experiment_note(name):
    return SCOPE_NOTES[EXPERIMENTS[name]] if name in EXPERIMENTS else ''


def bundled(name):
    if name not in BUNDLES:
        raise ValueError('未知内置模型')
    root = Path(sys._MEIPASS) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
    folder = {'NPC-890': 'models26', 'ANPC-26': 'models24',
              'ANPC-39': 'models23', 'ANPC-41': 'models22'}.get(name, 'models17')
    return load_model(root/folder/(name+'.json'))


def audit_roles(model, data, bundle):
    checked = check_step(data, bundle)
    calibration = None
    if bundle == 'VSC':
        root = Path(sys._MEIPASS) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
        calibration = json.loads((root/'vsc_calibration.json').read_bytes())
    result = audit_symmetry(model, data, calibration=calibration)
    result.update(step_checked=checked, nominal_step_us=BUNDLES.get(bundle))
    return result


def export_bundle(name, folder):
    model = bundled(name)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder/'model.json', model)
    files = export_sources(model, folder, bundle=name)
    write_json(folder/'bundle.json', dict(name=name, dt_us=BUNDLES[name], files=files,
               transfer_supported=False, formal_acceptance=False, version=__version__))


def evaluate_bundle(name, trace, folder):
    model = bundled(name)
    data = load_trace([trace])
    check_schema(model, data)
    checked = check_step(data, name)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder/'model.json', model)
    return evaluate(model, data, folder, bundle=name, time_ok=checked)


def refine_mirror(name, trace, folder):
    """Refit the carrier path on one training partition. No holdout reads."""
    from portswitch_sr.gate_path import fit_gate_paths
    from portswitch_sr.port_band import fit_port_bands
    original = bundled(name)
    data = load_trace([trace])
    check_schema(original, data)
    checked = check_step(data, name)
    root = Path(sys._MEIPASS) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
    maps = json.loads((root/'role_maps.json').read_bytes())[EXPERIMENTS.get(name, name)]
    choices = [m for m in maps if len(m.get('reverse', ())) == 1]
    if len(choices) != 1:
        raise ValueError('此任务需要一个反向电流端口及一组镜像映射。')
    spec = choices[0]
    staged, gates = fit_gate_paths(original, data, spec)
    trial, band = fit_port_bands(staged, data, spec)
    baseline = predict(original, data.X)
    new = predict(trial, data.X)
    if (np.any((baseline > 0) != (new > 0))
            or np.any((baseline == data.y) & (new != data.y))):
        raise RuntimeError('开发轨迹存在新增错误。')
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder/'model.json', trial)
    export_sources(trial, folder, bundle=name)
    report = dict(
        scope='training_only', parent=name, step_checked=checked, version=__version__,
        transfer_supported=False, formal_acceptance=False, spec=spec,
        data_sha256=hashlib.sha256(Path(trace).read_bytes()).hexdigest(),
        model_sha256=hashlib.sha256((folder/'model.json').read_bytes()).hexdigest(),
        gate_paths=gates, port_bands=band, before=_counts(data.y, baseline),
        after=_counts(data.y, new))
    conflicts = gate_conflicts(data)
    if conflicts:
        report['gate_conflicts'] = conflicts
    write_json(folder/'training.json', report)


def check_step(data, name):
    if not name:
        return False
    # The supplied cell and converter adapters encode binary gates. Generic
    # NPZ models may use positive gate amplitudes and keep their own semantics.
    for i, field in enumerate(data.names):
        if re.fullmatch(r'G[1-9]\d*(?:_prev\d*)?', field):
            values = data.X[:, i]
            if not ((values == 0) | (values == 1)).all():
                raise ValueError(f'{name} 内置模型要求门极列 {field} 只含 0 或 1，请核对极性与编码。')
    if data.time is None:
        return False
    same = data.group[1:] == data.group[:-1]
    increments = np.diff(data.time)[same]
    expected = BUNDLES[name]*1e-6
    if not len(increments) or not np.allclose(increments, expected, rtol=1e-6, atol=1e-13):
        raise ValueError(f'{name} 内置模型仅用于 {BUNDLES[name]} μs 数据，请核对步长。')
    return True

NAVY = '#122F46'
INK = '#19354A'
MUTED = '#536D7C'
PANEL = '#FFFFFF'
PAPER = '#EFF4F7'
TEAL = '#006E67'
PALE = '#E4F4F1'
FONT = 'Microsoft YaHei UI' if sys.platform == 'win32' else 'TkDefaultFont'


def font(pixels=14, bold=False):
    return FONT, -pixels, 'bold' if bold else 'normal'


def label(parent, text, size=14, *, color=INK, bold=False, **options):
    return tk.Label(parent, text=text, anchor='w', bg=parent.cget('bg'), fg=color,
                    font=font(size, bold), bd=0, highlightthickness=0, **options)


def short_name(paths):
    tail = f' 等 {len(paths)} 组' if len(paths) > 1 else ''
    name = paths[0].name
    return (name if len(name) < 24 else name[:10]+'…'+name[-10:])+tail



class Desktop:
    def __init__(self, root, output=None, *, testing=False):
        self.root = root
        self.testing = testing
        self.base = output or Path.home()/'Documents'/'PortSwitch-SR'
        self.last = None
        self.train = self.test = self.origin = ()
        self.demo_input = False
        self.builtin = None
        self.model = self.report = self.error = None
        self.events = queue.Queue()
        self.busy = False
        self.buttons = {}
        root.title('PortSwitch-SR  ·  开关状态预测')
        root.configure(bg=PAPER)
        root.minsize(930, 650)
        width = min(1120, max(930, root.winfo_screenwidth()-60))
        height = min(774, max(650, root.winfo_screenheight()-105))
        root.geometry(f'{width}x{height}')
        root.protocol('WM_DELETE_WINDOW', self.close)

        header = tk.Frame(root, bg=NAVY, padx=24, pady=15)
        header.pack(fill='x')
        mark = tk.Canvas(header, width=43, height=35, bg=NAVY, highlightthickness=0)
        mark.pack(side='left', padx=(0, 12))
        mark.create_line(3, 27, 15, 27, 15, 8, 29, 8, 29, 27, 40, 27,
                         width=3, fill='#56D8BC', joinstyle='round')
        for x in (3, 40):
            mark.create_oval(x-2, 25, x+2, 29, fill='#C4F9E9', outline='')
        label(header, 'PortSwitch-SR', 23, color='white', bold=True).pack(side='left')
        label(header, '开关状态预测', 15, color='#C0D1DC').pack(side='left', padx=16)
        self.button(header, 'demo', '运行内置示例', self.demo, 'demo').pack(side='right')
        self.button(header, 'help', '数据说明', self.help, 'light').pack(side='right', padx=10)

        self.dropdown = ttk.Combobox(header, state='readonly', width=17, font=font(14),
                           values=[f'{name}  实验' if name in EXPERIMENTS else f'{name}  ·  {dt} μs'
                               for name, dt in BUNDLES.items()])
        self.dropdown.set('选用内置模型')
        self.dropdown.bind('<<ComboboxSelected>>',
                           lambda event: self.import_model(self.dropdown.get().split()[0]))
        self.dropdown.pack(side='right', padx=(12, 8), ipady=4)

        footer = tk.Frame(root, bg=PANEL, padx=20, pady=10)
        footer.pack(side='bottom', fill='x')
        self.button(footer, 'open', '打开上次结果', self.open_last).pack(side='right')
        self.button(footer, 'base', '更改目录', self.set_base, 'light').pack(side='right', padx=8)
        self.location = label(footer, '', 13, color=MUTED)
        self.location.pack(fill='x', expand=True, padx=(2, 12))
        self.set_location()
        self.status = label(footer, '就绪。可先运行合成示例，或导入自己的数据。', 13)
        self.status.pack(fill='x', expand=True, padx=(2, 12))
        track = tk.Frame(root, height=4, bg=PAPER)
        track.pack(side='bottom', fill='x')
        self.bar = ttk.Progressbar(track, mode='indeterminate')
        self.bar.place(x=0, y=0, relwidth=1, relheight=1)

        body = tk.Frame(root, bg=PAPER, padx=19, pady=16)
        body.pack(fill='both', expand=True)
        left = tk.Frame(body, bg=PANEL, width=292)
        left.pack(side='left', fill='y', padx=(0, 15))
        left.pack_propagate(False)
        menu = tk.Frame(left, bg=PANEL, padx=18, pady=10)
        menu.pack(fill='both', expand=True)

        def title(number, text):
            row = tk.Frame(menu, bg=PANEL)
            row.pack(fill='x', pady=(1, 7))
            label(row, number, 14, color=TEAL, bold=True).pack(side='left')
            label(row, text, 16, bold=True).pack(side='left', padx=(10, 0))

        def line():
            tk.Frame(menu, bg='#E2EBEE', height=1).pack(fill='x', pady=10)

        title('01', '准备模型')
        self.button(menu, 'train', '选择训练轨迹', lambda: self.pick('train')).pack(fill='x')
        self.training = label(menu, '支持 CSV 或 NPZ', 12, color=MUTED)
        self.training.pack(fill='x', pady=(3, 7))
        self.fit_modes = [('generic', None)] + [
            (kind, name) for kind in ('ports', 'research')
            for name in BUNDLES if name not in EXPERIMENTS]
        dual_rail = [name for name in BUNDLES if name not in EXPERIMENTS
                     and len(fit_options(name, 'ports').get('x_rails') or []) == 2]
        self.fit_modes.extend((kind, name) for kind in ('bus', 'series', 'slew', 'complement') for name in dual_rail)
        choices = ['通用布尔搜索']
        for kind, name in self.fit_modes[1:]:
            title_text = {'ports': '端口拟合', 'research': '研究拟合',
                          'bus': '母线试验', 'series': '对偶试验', 'slew': '端口增量', 'complement': '互补门极'}[kind]
            suffix = '  ·  PySR' if fit_options(name, kind)['iterations'] else ''
            choices.append(f'{title_text}  ·  {name}{suffix}')
        self.fit_choice = ttk.Combobox(menu, state='readonly', values=choices, font=font(13))
        self.fit_choice.current(0)
        self.fit_choice.pack(fill='x', pady=(0, 6))
        pair = tk.Frame(menu, bg=PANEL)
        pair.pack(fill='x')
        self.button(pair, 'fit', '拟合模型', self.fit, 'primary').pack(
            side='left', expand=True, fill='x', padx=(0, 5))
        self.button(pair, 'model', '导入模型', self.import_model).pack(
            side='left', expand=True, fill='x')
        self.current = label(menu, '当前未载入模型', 12, color=TEAL)
        self.current.pack(fill='x', pady=(5, 0))
        line()
        title('02', '评估轨迹')
        self.button(menu, 'test', '选择评估轨迹', lambda: self.pick('test')).pack(fill='x')
        self.evaluation = label(menu, '建议选择独立轨迹', 12, color=MUTED)
        self.evaluation.pack(fill='x', pady=(3, 7))
        self.button(menu, 'evaluate', '运行单步与递推评估', self.evaluate, 'primary').pack(fill='x')
        line()
        title('03', '导出规则')
        row = tk.Frame(menu, bg=PANEL)
        row.pack(fill='x')
        self.button(row, 'export', '导出三版规则', self.export).pack(side='left', expand=True, fill='x', padx=(0, 4))
        self.button(row, 'roles', '对称核验', self.roles).pack(side='left', expand=True, fill='x')
        label(menu, 'Python   /   C99   /   C++11   /   Fortran', 12, color=MUTED).pack(
            fill='x', pady=(5, 0))
        label(menu, f'v{__version__}   ·   本地运行', 12, color=MUTED).pack(side='bottom', fill='x')

        main = tk.Frame(body, bg=PAPER)
        main.pack(side='left', fill='both', expand=True)
        row = tk.Frame(main, bg=PAPER)
        row.pack(fill='x', pady=(1, 10))
        label(row, '错误次数', 20, bold=True).pack(side='left')
        self.scope = label(row, '等待完整评估', 13, color=MUTED)
        self.scope.pack(side='right')
        cards = tk.Frame(main, bg=PAPER)
        cards.pack(fill='x')
        self.cards = {}
        for j, (key, title_text) in enumerate(MODES.items()):
            cards.columnconfigure(j, weight=1, uniform='card')
            box = tk.Frame(cards, bg=PANEL, padx=16, pady=11)
            box.grid(row=0, column=j, sticky='nsew', padx=(0, 6) if not j else (6, 0))
            top = tk.Frame(box, bg=PANEL)
            top.pack(fill='x')
            label(top, title_text, 15, bold=True).pack(side='left')
            badge = label(top, '待核', 13, bold=True)
            badge.pack(side='right')
            label(top, 'X 判定  ', 13, color=MUTED).pack(side='right')
            numbers = tk.Frame(box, bg=PANEL)
            numbers.pack(fill='x', pady=4)
            x_count = label(numbers, '', 22, bold=True)
            s_count = label(numbers, '', 22, bold=True)
            for i, value in enumerate((x_count, s_count)):
                numbers.columnconfigure(i, weight=1, uniform='metric')
                value.grid(row=0, column=i, sticky='ew')
            info = label(box, '误开  —     漏开  —', 13, color=MUTED)
            info.pack(fill='x')
            total = label(box, '', 12, color=MUTED)
            total.pack(fill='x', pady=(3, 0))
            self.cards[key] = (badge, x_count, s_count, info, total)
        label(main, '按完整评估集的 X 错误次数判定    0 次零错   ·   1–9 次容差   ·   10 次及以上超限   ·   缺测待核',
              13, color=MUTED).pack(fill='x', pady=(8, 11))
        table = tk.Frame(main, bg=PANEL, padx=13, pady=11)
        table.pack(fill='both', expand=True)
        tools = tk.Frame(table, bg=PANEL)
        tools.pack(fill='x', pady=(0, 7))
        label(tools, '逐器件结果', 16, bold=True).pack(side='left')
        self.groups = ttk.Combobox(tools, state='disabled', width=15, font=font(13))
        self.groups.pack(side='right')
        self.groups.bind('<<ComboboxSelected>>', lambda event: self.show_rows())
        label(tools, '筛选表格   ', 12, color=MUTED).pack(side='right')
        label(table, 'X 记录通断错误。S 包含 X 错误和导通路径错误，两列不能相加。', 12, color=MUTED).pack(
            side='bottom', fill='x', pady=(8, 0))
        style = ttk.Style(root)
        style.theme_use('clam')
        style.map('TCombobox', fieldbackground=[('readonly', PANEL)],
                  foreground=[('readonly', INK)], background=[('readonly', PANEL)],
                  selectbackground=[('readonly', PANEL)], selectforeground=[('readonly', INK)])
        style.configure('Data.Treeview', background=PANEL, foreground=INK, fieldbackground=PANEL,
                        rowheight=29, font=font(13), borderwidth=0)
        style.configure('Data.Treeview.Heading', font=font(13, True), foreground=INK,
                        background='#E7EFF2', relief='flat', padding=(3, 5))
        style.map('Data.Treeview', background=[('selected', TEAL)], foreground=[('selected', 'white')])
        style.configure('TProgressbar', thickness=3, troughcolor=PAPER, background='#279F8E',
                        lightcolor='#279F8E', darkcolor='#279F8E', borderwidth=0)
        columns = ('模式', '器件', '判断数', '误开', '漏开', 'X 错误', 'S 错误')
        self.table = ttk.Treeview(table, columns=columns, show='headings',
                                  style='Data.Treeview', height=5, selectmode='browse')
        for field, width in zip(columns, (86, 55, 80, 60, 60, 68, 68)):
            self.table.heading(field, text=field)
            self.table.column(field, width=width, minwidth=44, anchor='center')
        scroll = ttk.Scrollbar(table, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.tag_configure('alt', background='#F3F7F8')
        scroll.pack(side='right', fill='y')
        self.table.pack(fill='both', expand=True)
        self.empty = label(self.table.master, '运行内置示例，查看四路开关的评估与导出结果。', 14, color=MUTED)
        label(main, DISCLAIMER, 12, color=MUTED).pack(fill='x', pady=(9, 0))
        self.show(None)
        self.controls()
        root.after(40, self.poll)

    def button(self, parent, key, text, action, kind='secondary'):
        bg, fg, active = {'primary': (TEAL, 'white', '#005C56'),
                          'demo': ('#5DE0BE', '#0D3340', '#98EACE'),
                          'secondary': ('#E7EFF3', INK, '#D7E6EB'),
                          'light': (parent.cget('bg'), '#DAE7EE' if parent.cget('bg') == NAVY else TEAL,
                                    parent.cget('bg'))}[kind]
        widget = tk.Button(parent, text=text, command=action, bg=bg, fg=fg, bd=0,
                           font=font(14, True), relief='flat', cursor='hand2', takefocus=True,
                           activebackground=active, activeforeground=fg, disabledforeground='#859CA6',
                           highlightthickness=0, padx=11, pady=6)
        widget.idle_bg = bg
        self.buttons[key] = widget
        return widget

    def controls(self):
        required = {'fit': bool(self.train), 'evaluate': bool(self.model and self.test),
                    'export': bool(self.model), 'roles': bool(self.model and self.train), 'open': self.last is not None}
        self.dropdown.configure(state='disabled' if self.busy else 'readonly')
        self.fit_choice.configure(state='disabled' if self.busy else 'readonly')
        for key, button in self.buttons.items():
            enabled = not self.busy and required.get(key, True)
            button.config(state='normal' if enabled else 'disabled',
                          bg=button.idle_bg if enabled else '#E9EFF2')

    def set_location(self):
        path = str(self.base)
        self.location.config(text='输出目录   '+(path if len(path) < 65 else '…'+path[-61:]))

    def show(self, report):
        self.report = report
        self.group_keys = list(report['one_step']['by_group']) if report else []
        self.groups.configure(values=['全部工况']+['工况 '+key for key in self.group_keys],
                              state='readonly' if report else 'disabled')
        self.groups.current(0)
        self.table.delete(*self.table.get_children())
        if report is None:
            self.empty.place(relx=.5, rely=.53, anchor='center')
            self.scope.config(text='等待完整评估')
        else:
            self.empty.place_forget()
            scope = '合成演示' if report['scope'] == 'synthetic_demo' else '已选轨迹'
            if report['same_source']:
                scope = '与训练文件重叠'
            self.scope.config(text=f"{scope}    {report['groups']} 组  ·  {report['rows']:,} 步")
        palette = {'zero': TEAL, 'tolerance': '#976000', 'over_limit': '#B03B30', 'pending': MUTED}
        for key, (badge, x_count, s_count, info, total) in self.cards.items():
            result = report[key] if report else None
            level = result['x_status'] if result else 'pending'
            badge.config(text=LEVELS[level], fg=palette[level])
            x_text, s_text, judgments = error_counts(result)
            size = max(12, min(22, 190 // len(s_text)))
            x_count.config(text=x_text, font=font(size, True))
            s_count.config(text=s_text, font=font(size, True))
            total.config(text=judgments)
            info.config(text=(f"误开  {result['false_on']:,}      漏开  {result['false_off']:,}"
                              if result else '误开  —      漏开  —'))
        if report:
            self.show_rows()

    def show_rows(self):
        self.table.delete(*self.table.get_children())
        if self.report is None:
            return
        index = self.groups.current()
        for key in MODES:
            result = self.report[key]
            if index > 0:
                result = result['by_group'][self.group_keys[index-1]]
            for j, (name, values) in enumerate(result['by_channel'].items()):
                cells = [f'{v:,}' for v in (values['labels'], values['false_on'],
                                            values['false_off'], values['x_errors'], values['s_errors'])]
                self.table.insert('', 'end', values=[MODES[key], name, *cells],
                                  tags=('alt',) if j % 2 else ())

    def start(self, text, work, success):
        if self.busy:
            return
        self.busy, self.error = True, None
        self.status.config(text=text, fg=TEAL)
        self.controls()
        self.bar.start(12)

        def worker():
            try:
                self.events.put((success, work()))
            except Exception as exc:
                self.events.put((None, str(exc) or type(exc).__name__))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            callback, result = self.events.get_nowait()
        except queue.Empty:
            pass
        else:
            self.busy = False
            self.bar.stop()
            if callback is not None:
                try:
                    callback(result)
                except Exception as exc:
                    callback, result = None, str(exc)
            if callback is None:
                self.error = result
                self.status.config(text='本次操作未完成，请检查输入与输出目录。', fg='#AA3527')
                if not self.testing:
                    messagebox.showerror('操作未完成', result[:1100], parent=self.root)
            self.controls()
        self.root.after(40, self.poll)

    def finish(self, path, note, *, show_name=True):
        self.last = path
        self.status.config(text=note+'   ·   '+path.name if show_name else note, fg=TEAL)

    def demo(self):
        base = self.base

        def work():
            folder = create_run(base, 'demo')
            return folder, *run_demo(folder)

        def done(result):
            folder, self.model, report = result
            self.origin = self.train = (folder/'train.csv',)
            self.test = (folder/'evaluate.csv',)
            self.demo_input, self.builtin = True, None
            self.dropdown.set('选用内置模型')
            self.training.config(text='合成示例   ·   train.csv')
            self.evaluation.config(text='合成示例   ·   evaluate.csv')
            self.current.config(text='当前模型   ·   合成示例')
            self.show(report)
            self.finish(folder, '示例完成，已保存数据、模型、评估报告与四语言源码')

        self.show(None)
        self.start('生成合成轨迹，正在拟合、评估和导出…', work, done)

    def pick(self, role):
        paths = filedialog.askopenfilenames(parent=self.root,
                title='选择训练轨迹' if role == 'train' else '选择评估轨迹',
                filetypes=[('轨迹文件', '*.npz *.csv'), ('NPZ', '*.npz'), ('CSV', '*.csv')])
        if paths:
            selection = tuple(Path(p).resolve() for p in paths)
            if role == 'train':
                self.train = selection
                self.training.config(text=short_name(selection))
                self.status.config(text='已选择训练轨迹，点击拟合模型后生效。', fg=INK)
            else:
                self.test = selection
                self.demo_input = False
                self.evaluation.config(text=short_name(selection))
                self.show(None)
                self.status.config(text='已选择评估轨迹，点击运行评估。', fg=INK)
            self.controls()

    def fit(self):
        selection, base = self.train, self.base
        kind, name = self.fit_modes[self.fit_choice.current()]
        python = None
        if name and fit_options(name, kind)['iterations']:
            python = filedialog.askopenfilename(parent=self.root,
                        title='选择已配置 PySR 和 Julia 的可信 Python 解释器',
                        filetypes=[('Python', 'python.exe'), ('全部文件', '*')])
            if not python:
                return
            if not messagebox.askokcancel('研究拟合', f'将使用以下程序读取训练数据并执行本地搜索。\n'
                                          f'{python}\n请仅运行可信的解释器。', parent=self.root):
                return

        def work():
            data = load_trace(selection)
            folder = create_run(base, 'fit')
            if name:
                return folder, fit_profile(data, folder, name, kind, python)
            return folder, fit_model(data, folder)

        def done(result):
            folder, self.model = result
            self.origin, self.builtin = selection, None
            self.dropdown.set('选用内置模型')
            self.current.config(text='已拟合  ·  '+self.fit_choice.get())
            self.finish(folder, '已保存模型与拟合记录，请选择评估轨迹')

        self.show(None)
        self.start('正在运行'+self.fit_choice.get()+'，数据较大时请稍候…', work, done)

    def import_model(self, name=None):
        if name is None:
            path = filedialog.askopenfilename(parent=self.root, title='选择 model.json',
                                               filetypes=[('模型文件', '*.json')])
            if not path:
                return
        self.show(None)
        self.model, self.builtin, self.origin = None, None, ()
        self.current.config(text='当前未载入模型')
        self.dropdown.set('选用内置模型')

        def done(model):
            self.model, self.builtin = model, name
            if name:
                info = f'{name}  ·  {BUNDLES[name]} μs'
                self.dropdown.set(info)
                label = '实验' if name in EXPERIMENTS else '内置'
                self.current.config(text=label+'   ·   '+info+'   ·   不支持迁移')
                msg = experiment_note(name) or '点击「导出三版规则」查看拓扑对偶报告。评估需匹配的 NPZ。'
                self.status.config(text=msg, fg=TEAL)
            else:
                self.current.config(text='已导入   ·   '+short_name([Path(path)]))
                self.status.config(text='已导入模型，可评估或导出。', fg=TEAL)

        self.start('正在校验模型表达式…', lambda: bundled(name) if name else load_model(Path(path)), done)

    def evaluate(self):
        model, selection, base = self.model, self.test, self.base
        demo, bundle = self.demo_input, self.builtin
        same = bool(set(selection) & set(self.origin))

        def work():
            data = load_trace(selection)
            check_schema(model, data)
            time_ok = check_step(data, bundle)
            folder = create_run(base, 'evaluation')
            write_json(folder/'model.json', model)
            report = evaluate(model, data, folder, demo=demo, same_source=same,
                              bundle=bundle, time_ok=time_ok)
            return folder, report

        def done(result):
            folder, report = result
            self.show(report)
            self.finish(folder, evaluation_notice(report), show_name=False)

        self.show(None)
        self.start('正在逐器件评估，递推时仅回送状态…', work, done)

    def roles(self):
        model, selection, base, bundle = self.model, self.train, self.base, self.builtin

        def work():
            data = load_trace(selection)
            result = audit_roles(model, data, bundle)
            folder = create_run(base, 'symmetry')
            write_json(folder/'symmetry.json', result)
            return folder, write_report(folder, result, bundle)

        def done(result):
            self.finish(*result)

        self.start('正在检查电压、电流约束和器件角色…', work, done)

    def export(self):
        model, base, bundle = self.model, self.base, self.builtin

        def work():
            folder = create_run(base, 'source')
            write_json(folder/'model.json', model)
            export_sources(model, folder, bundle=bundle)
            return folder, json.loads((folder/'operations.json').read_bytes())

        def done(result):
            path, counts = result
            text = '算子　原版 {original} → 精简 {compact} → 共享 {factored}'.format(**counts)
            if (path/'dual/model.c').is_file():
                metrics = json.loads((path/'dual/complexity.json').read_bytes())
                text += ' → 对偶 ' + str(metrics['after']) + '　dual/model.c'
            if (path/'loop/model.c').is_file():
                text += '　loop/model.c'
            if (path/'endpoints/model.c').is_file():
                metrics = json.loads((path/'endpoints/complexity.json').read_bytes())
                text = f"共享 {counts['factored']}　端点复训 {metrics['after']}　endpoints/model.c"
            text += '　对偶报告 roles.html' if bundle else '　详见 operations.json'
            self.finish(path, text, show_name=False)

        self.start('正在生成源码与规则表…', work, done)

    def set_base(self):
        path = filedialog.askdirectory(parent=self.root, title='选择输出目录，每次自动新建子目录')
        if path:
            self.base = Path(path).resolve()
            self.set_location()

    def open_last(self):
        try:
            open_folder(self.last)
        except OSError as exc:
            messagebox.showerror('目录不可用', str(exc), parent=self.root)

    def help(self):
        messagebox.showinfo('数据与模型说明',
            '可用一份 NPZ，或多份等步长 CSV，每个 CSV 是一条独立轨迹。训练与评估请分别选择。\n\n'
            'CSV 使用 UTF-8 表头，单器件示例为 time,vfvd,G1,vce1,ice1,S1。'
            '多器件按编号递增，压降在每条轨迹内保持常数，前两行用于历史。'
            '状态 0 为关断，1 为二极管，2 为受控导通。运行示例后可直接查看 CSV 模板。\n\n'
            'NPZ 需要 X、names、channels、group、y，可另带 time。'
            '内置模型的当拍及历史门极只接受 0、1。'
            'y 使用 −1 二极管、0 关断、+1 受控导通。评估必须匹配已载入模型的全部列与顺序。\n\n'
            '请保留原始精度及正零和负零，转换时不要把 -0 改成 0。部分模型会读取符号位。'
            'evaluation.json 中的 signed_zeros 按电压、电流历史列统计正负零。提示仅供核对，不会改写数据或调整误差。\n\n'
            '训练轨迹下方选择搜索方式。端口拟合、研究拟合和母线试验需匹配拓扑、列序与时间戳。'
            '母线试验使用两拍直流电压修正续流，证据不足时沿用端口拟合。'
            '对偶试验为共用门极指令的反向串联器件搜索电流路径。'
            '端口增量试验按训练电流的典型变化量判断能否外推。互补门极试验将开启沿与保持段分开，用镜像端口电流区分通路。'
            '标为 PySR 的选项需指定已配置 PySR 和 Julia 的可信 Python，其余方式可独立运行。'
            '拟合后须用留出录波评估，accuracy.csv 保存 X 和 S 的错误次数及准确率。\n\n'
            '导出保留原版 export、精简版 compact 和布尔共享版 factored。NPC 与 NPC-890 另附端点复训实验 endpoints/model.c，可导入同目录 model.json 评估。仅限原控制、原精度、10 μs。通过四阶段等价核验时额外生成 loop/model.c。内置模型另有离线对偶报告 roles.html。若布尔对偶化简后算子数减少，还会生成 dual/model.c。对称核验使用训练轨迹，需包含电气量、端口、母线及完整历史。内置模型仅限对应步长与原控制条件，'
            '不支持迁移。NPC 从 10 μs 改到 5 μs、VSC 同步长改变门极均曾出现大量误判。\n\n'
            'NPC-890 为实验备选。'+experiment_note('NPC-890')+'\n\n'
            'ANPC-26、ANPC-39 和 ANPC-41 均为实验模型，X 等于本拍门极，仅限原控制。\n\n'
            '报告中的 X 按每种模式的整个评估集计数，容差不等于零错。'+DISCLAIMER,
            parent=self.root)

    def close(self):
        if self.busy:
            self.status.config(text='正在写入或计算，请等待本次操作结束后再关闭。')
        else:
            self.root.destroy()


def gui_test(folder):
    """Exercise the real Tk event loop and the background demo without dialogs."""
    folder.mkdir(parents=True, exist_ok=False)
    root = tk.Tk()
    root.withdraw()
    app = Desktop(root, output=folder, testing=True)
    root.update_idletasks()
    initial = [card[0].cget('text') for card in app.cards.values()]
    report = {}
    actions = []
    errors = []
    ticks = 0

    def poll():
        nonlocal ticks
        ticks += 1
        if app.busy:
            root.after(20, poll)
            return
        if app.error:
            errors.append(app.error)
        elif len(actions) == 0:
            actions.append('demo')
            if len(app.table.get_children()) != 8:
                errors.append('Missing channel rows')
            else:
                app.buttons['evaluate'].invoke()
                root.after(20, poll)
                return
        elif len(actions) == 1:
            actions.append('evaluate')
            for key, (_, x_count, s_count, _, total) in app.cards.items():
                if (x_count['text'], s_count['text'], total['text']) != error_counts(app.report[key]):
                    errors.append('Incorrect error counts for '+key)
            app.buttons['export'].invoke()
            root.after(20, poll)
            return
        elif len(actions) == 2:
            actions.append('export')
            report['demo_final'] = [card[0].cget('text') for card in app.cards.values()]
            report['demo_rows'] = len(app.table.get_children())
            app.dropdown.current(list(BUNDLES).index('ANPC-26'))
            app.dropdown.event_generate('<<ComboboxSelected>>')
            root.after(50, poll)
            return
        elif len(actions) == 3:
            actions.append('load-experiment')
            if app.builtin != 'ANPC-26':
                errors.append('Failed to select the experimental model')
            else:
                app.buttons['export'].invoke()
                root.after(20, poll)
                return
        elif len(actions) == 4:
            actions.append('export-experiment')
            if not (app.last/'SCOPE.txt').is_file():
                errors.append('Missing experiment notice')
            else:
                app.dropdown.current(list(BUNDLES).index('NPC-890'))
                app.dropdown.event_generate('<<ComboboxSelected>>')
                root.after(50, poll)
                return
        elif len(actions) == 5:
            actions.append('load-npc')
            if app.builtin != 'NPC-890' or app.status.cget('text') != experiment_note('NPC-890'):
                errors.append('Failed to select the NPC experiment')
            else:
                app.buttons['export'].invoke()
                root.after(20, poll)
                return
        else:
            actions.append('export-npc')
            note = app.last/'SCOPE.txt'
            if not note.is_file() or note.read_text(encoding='utf8').strip() != experiment_note('NPC-890'):
                errors.append('Missing NPC experiment notice')
        root.quit()

    def task_timeout():
        errors.append('Tk timeout')
        root.quit()

    app.buttons['demo'].invoke()
    root.after(20, poll)
    root.after(60000, task_timeout)
    root.mainloop()
    report.update(ok=False, actions=actions, ticks=ticks, errors=errors, initial=initial,
                  final=[card[0].cget('text') for card in app.cards.values()],
                  table_rows=len(app.table.get_children()))
    root.destroy()
    report['ok'] = bool(not errors and actions == [
        'demo', 'evaluate', 'export', 'load-experiment', 'export-experiment', 'load-npc', 'export-npc']
                         and initial == ['待核', '待核'] and report.get('demo_final') == ['零错', '零错']
                         and report.get('demo_rows') == 8 and app.last
                         and (app.last/'operations.json').is_file()
                         and all((app.last/sub/p).is_file() for p in LANGUAGES.values()
                                 for sub in ('export', 'compact', 'factored')))
    write_json(folder/'gui_test.json', report)
    if not report['ok']:
        raise RuntimeError(str(report))


def main():
    parser = argparse.ArgumentParser(prog='PortSwitch-SR')
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--self-test', type=Path, metavar='NEW_FOLDER')
    options.add_argument('--gui-test', type=Path, metavar='NEW_FOLDER')
    options.add_argument('--export-bundled', nargs=2, metavar=('NAME', 'NEW_FOLDER'))
    options.add_argument('--evaluate-bundled', nargs=3, metavar=('NAME', 'TRACE', 'NEW_FOLDER'))
    options.add_argument('--symmetry-bundled', nargs=3, metavar=('NAME', 'TRAIN', 'NEW_FOLDER'))
    options.add_argument('--refine-mirror', nargs=3, metavar=('NAME', 'TRAIN', 'NEW_FOLDER'))
    options.add_argument('--fit-ports', nargs=3, metavar=('NAME', 'TRAIN', 'NEW_FOLDER'))
    options.add_argument('--fit-bus', nargs=3, metavar=('NAME', 'TRAIN', 'NEW_FOLDER'))
    options.add_argument('--fit-complement', nargs=3, metavar=('NAME', 'TRAIN', 'NEW_FOLDER'))
    options.add_argument('--fit-slew', nargs=3, metavar=('NAME', 'TRAIN', 'NEW_FOLDER'))
    options.add_argument('--fit-series', nargs=3, metavar=('NAME', 'TRAIN', 'NEW_FOLDER'))
    options.add_argument('--fit-research', nargs=3, metavar=('NAME', 'TRAIN', 'NEW_FOLDER'))
    options.add_argument('--evaluate-fit', nargs=3, metavar=('MODEL', 'TRACE', 'NEW_FOLDER'))
    parser.add_argument('--python', type=Path, help='Trusted Python for the PySR research profiles')
    args = parser.parse_args()
    if args.python and not args.fit_research:
        parser.error('--python is only used with --fit-research')
    profiles = {kind: getattr(args, 'fit_'+kind) for kind in ('ports', 'research', 'bus', 'series', 'slew', 'complement')}
    selected = [key for key, value in profiles.items() if value]
    if selected:
        kind, = selected
        name, train, output = profiles[kind]
        data = load_trace([train])
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=False)
        fit_profile(data, folder, name.upper(), kind, args.python)
    elif args.evaluate_fit:
        model, trace, output = args.evaluate_fit
        rule = load_model(Path(model))
        data = load_trace([trace])
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=False)
        evaluate(rule, data, folder)
    elif args.self_test:
        self_test(args.self_test)
    elif args.gui_test:
        gui_test(args.gui_test)
    elif args.evaluate_bundled:
        name, trace, output = args.evaluate_bundled
        evaluate_bundle(name.upper(), Path(trace), Path(output))
    elif args.refine_mirror:
        name, trace, output = args.refine_mirror
        refine_mirror(name.upper(), Path(trace), Path(output))
    elif args.symmetry_bundled:
        name, trace, output = args.symmetry_bundled
        data = load_trace([trace])
        result = audit_roles(bundled(name.upper()), data, name.upper())
        Path(output).mkdir(parents=True, exist_ok=False)
        write_json(Path(output)/'symmetry.json', result)
        write_report(Path(output), result, name.upper())
    elif args.export_bundled:
        name, output = args.export_bundled
        export_bundle(name.upper(), Path(output))
    else:
        root = tk.Tk()
        Desktop(root)
        root.mainloop()


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if sys.stderr:
            print(str(exc), file=sys.stderr)
        if len(sys.argv) == 1:
            messagebox.showerror('PortSwitch-SR 启动失败', str(exc))
        raise SystemExit(1)
