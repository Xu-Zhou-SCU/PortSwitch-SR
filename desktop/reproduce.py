"""Unattended PortSwitch-SR fits and separate, frozen-model step tests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

if __name__ == '__main__' and not getattr(sys, 'frozen', False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from portswitch_sr import __version__
from portswitch_sr.audit import _group_rows
from portswitch_sr.compact import compact_export, simplify
from portswitch_sr.physics import Trace, predict, recursive_predictions
from portswitch_sr.search import fit

RECIPE = 'complement-1'
MIRROR_RECIPE = 'paired-phase-1'
BASE = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))
# Physical input layouts, independent of observed state labels and step size.
LAYOUTS = {'TNPC': (4, 4, False), 'NPC': (4, 6, False),
           'ANPC': (6, 6, False), 'VSC': (6, 6, True)}


def sha(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def layout(name):
    ng, n, phases = LAYOUTS[name]
    gates = [f'G{j+1}' for j in range(ng)]
    history = [f's{j+1}_prev' for j in range(n)]
    device = [f'{kind}{j+1}' for kind in ('vce', 'ice') for j in range(n)]
    inputs = gates + [g+'_prev' for g in gates]
    if phases:
        inputs += history
        ports = device + ['io14', 'io36', 'io52', 'udc']
    else:
        ports = ['io', 'Udcp1', 'Udcn1'] + device
    for lag in (['', '2', '3'] if phases else ['', '2']):
        inputs.extend(p+'_prev'+lag for p in ports)
    if not phases:
        inputs += history
    return inputs + ['vfvd'], [f'S{j+1}' for j in range(n)]


def identify(t):
    names = [c for c in LAYOUTS if (t.names, t.channels) == layout(c)]
    if len(names) != 1:
        raise ValueError('无法匹配端口、门极与历史列，请检查输入名称和顺序。')
    for i, field in enumerate(t.names):
        if re.fullmatch(r'G\d+(_prev)?', field) and not np.isin(t.X[:, i], [0, 1]).all():
            raise ValueError('门极应为二值。')
    return names[0]


def step_us(t):
    if t.time is None or not len(t.time) or not np.isfinite(t.time).all():
        raise ValueError('需要每个工况的原始时间戳，单位为秒。')
    dt = None
    for _, ids in _group_rows(t.group, len(t.X)):
        if len(ids) < 2 or ids[-1]-ids[0] != len(ids)-1:
            raise ValueError('每组至少要有两个连续样本。')
        diff = np.diff(t.time[ids])*1e6
        if dt is None:
            dt = float(np.median(diff))
        if not np.isfinite(dt) or dt <= 0 or not np.allclose(diff, dt, rtol=1e-7, atol=0):
            raise ValueError('时间戳应递增，组内和组间步长须一致。')
    return float(f'{dt:.10g}')


def settings(name, seed):
    src = BASE/'examples'/('support36_'+name.lower()+'.json')
    plan = json.loads(src.read_bytes())
    opts = dict(plan['common'])
    opts.update(plan['methods']['share'])
    opts.update(iterations=0, seed=seed, x_decay='bus_guard')
    if len(opts.get('x_rails') or []) == 2:
        opts['path_pairs'] = 'held_port'
    return opts, sha(src)


def train(src, out, seed=97, *, mirror=False):
    if type(mirror) is not bool:
        raise ValueError('Invalid mirror flag')
    if not 0 <= seed < 2**32:
        raise ValueError('Invalid seed')
    out.mkdir(parents=True, exist_ok=False)
    h = sha(src)
    t = Trace.read(src)
    name, dt = identify(t), step_us(t)
    opts, plan = settings(name, seed)
    if mirror:
        opts.update(mirror_training=True, mirror_phase='paired')
    lock = dict(version=__version__, recipe=MIRROR_RECIPE if mirror else RECIPE, topology=name, step_us=dt,
                seed=seed, options=opts, plan_sha256=plan, train_sha256=h,
                numpy=np.__version__, python=sys.version.split()[0])
    write(out/'plan.json', lock)
    model, audit = fit(t, **opts)
    if mirror and (model['search'].get('mirror_phase') != 'paired'
                   or audit['mirror_training']['total_rows'] != 2*len(t.X)):
        raise ValueError('未确认镜像训练覆盖全部训练轨迹。')
    if sha(src) != h:
        raise ValueError('训练文件在运行期间发生变化。')
    write(out/'model.json', model)
    write(out/'archive.json', audit)
    graph = compact_export(model, out/'export', factor=True)
    files = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    info = dict(topology=name, step_us=dt, rows=len(t.X), seed=seed, ops=graph['after'],
                files=files, evaluation='pending', formal_acceptance=False)
    write(out/'frozen.json', info)
    return info


def counts(y, pred):
    fp = int(np.count_nonzero((y == 0) & (pred > 0)))
    fn = int(np.count_nonzero((y > 0) & (pred == 0)))
    x = fp + fn
    return dict(decisions=y.size, false_on=fp, false_off=fn, x_errors=x,
                s_errors=int(np.count_nonzero(y != pred)))


def frozen(folder):
    record = json.loads((folder/'frozen.json').read_bytes())
    expected = {'plan.json', 'model.json', 'archive.json'}
    expected.update('export/'+name for name in ('model.json', 'model.c', 'model.cpp', 'model.f90',
                                                'model.py', 'rules.csv', 'rules.tex', 'complexity.json'))
    if set(record['files']) != expected:
        raise ValueError('冻结文件清单不完整。')
    for rel in expected:
        if sha(folder/rel) != record['files'][rel]:
            raise ValueError('冻结内容已改变。')
    plan = json.loads((folder/'plan.json').read_bytes())
    recipe = MIRROR_RECIPE if plan['options'].get('mirror_training') else RECIPE
    if plan['recipe'] != recipe or plan['step_us'] != record['step_us']:
        raise ValueError('Invalid fit record')
    return plan, json.loads((folder/'model.json').read_bytes()), record['files']['model.json']


def traces(paths):
    data, hashes, groups, used = [], [], [], set()
    for path in paths:
        h = sha(path)
        t = Trace.read(path)
        if h in hashes or h != sha(path):
            raise ValueError('目标文件重复或发生变化。')
        hashes.append(h)
        name, dt = identify(t), step_us(t)
        if data and (name != topology or not np.isclose(dt, step, rtol=1e-7, atol=0)):
            raise ValueError('同一次评估的所有轨迹必须具有相同拓扑和步长。')
        topology, step = name, dt
        for key, ids in _group_rows(t.group, len(t.X)):
            if key in used:
                raise ValueError('请为不同目标工况提供唯一的组号。')
            used.add(key)
        groups.append(t.group.astype(str))
        data.append(t)
    if not data:
        raise ValueError('至少需要一条目标轨迹。')
    t = data[0]
    d = Trace(np.vstack([a.X for a in data]), t.names, np.vstack([a.y for a in data]),
              t.channels, np.concatenate(groups), np.concatenate([a.time for a in data]))
    return d, hashes, topology, step


def evaluate(folder, paths, out, cross):
    plan, model, digest = frozen(folder)
    d, hashes, topology, dt = traces(paths)
    src = plan['step_us']
    same = np.isclose(src, dt, rtol=1e-7, atol=0)
    if same == cross:
        raise ValueError('跨步长测试要求不同的步长。同一步长请使用 check。')
    if plan['train_sha256'] in hashes:
        raise ValueError('禁止以原训练文件作为评估文件。')
    if topology != plan['topology'] or (model['inputs'], model['channels']) != (d.names, d.channels):
        raise ValueError('训练和评估拓扑或列顺序不一致。')
    out.mkdir(parents=True, exist_ok=False)
    m = simplify(model)
    summary = dict(topology=topology, seed=plan['seed'], model_sha256=digest,
                   training_step_us=src, evaluation_step_us=dt,
                   evaluation_sha256=hashes, cross_step=bool(cross),
                   provenance='user_supplied', formal_acceptance=False)
    arrays, rows = {}, []
    for mode in ('one_step', 'feedback'):
        p = predict(m, d.X) if mode == 'one_step' else recursive_predictions(m, d)
        total = counts(d.y, p)
        x = total['x_errors']
        total['x_status'] = 'zero' if x == 0 else 'tolerance' if x < 10 else 'over'
        summary[mode] = total
        arrays[mode] = p
        for group, idx in _group_rows(d.group, len(p)):
            for j, channel in enumerate(d.channels):
                rows.append(dict(mode=mode, group=group, channel=channel,
                                 **counts(d.y[idx, j], p[idx, j])))
    with (out/'devices.csv').open('x', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out/'predictions.npz', truth=d.y, group=d.group, time=d.time, **arrays)
    write(out/'evaluation.json', summary)
    return summary


def guard(event, args):
    # The standalone search never needs a network client, a shell or a worker.
    if event.startswith(('socket.connect', 'socket.getaddrinfo', 'socket.sendto',
                         'subprocess.Popen', 'os.system', 'os.spawn', 'os.exec')):
        raise PermissionError('Offline run refused '+event)


def gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime
    window = tk.Tk()
    window.title('PortSwitch-SR  ·  独立搜索与步长验证')
    panel = ttk.Frame(window, padding=24)
    panel.pack(fill='both', expand=True)
    ttk.Label(panel, text='PortSwitch-SR   /   独立搜索', font=('Microsoft YaHei UI', 16, 'bold')).pack(anchor='w')
    ttk.Label(panel, text='从带时间戳的 NPZ 轨迹识别输入格式。固定配置与种子 97，自动导出公式和 C 代码。').pack(pady=12)
    status = tk.StringVar(value='训练与评估分开运行。跨步长测试请提供真实的不同仿真步长轨迹。')
    executor = ThreadPoolExecutor(1)
    def start(action):
        fitting = action in ('fit', 'mirror')
        if fitting:
            src = filedialog.askopenfilename(title='选择训练轨迹', filetypes=[('NPZ', '*.npz')])
            if not src:
                return
        else:
            folder = filedialog.askdirectory(title='选择包含 frozen.json 的搜索结果目录')
            if not folder:
                return
            paths = filedialog.askopenfilenames(title='选择全部目标工况', filetypes=[('NPZ', '*.npz')])
            if not paths:
                return
        dest = filedialog.askdirectory(title='选择结果存放位置，自动新建目录')
        if not dest:
            return
        out = Path(dest)/(action+'-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
        for b in buttons:
            b.config(state='disabled')
        status.set('正在计算，请保留窗口。')
        task = (executor.submit(train, Path(src), out, mirror=action == 'mirror') if fitting else
                executor.submit(evaluate, Path(folder), list(map(Path, paths)), out, action == 'cross'))
        def done():
            if not task.done():
                window.after(300, done)
                return
            for b in buttons:
                b.config(state='normal')
            try:
                result = task.result()
                if fitting:
                    text = f"{result['topology']}   {result['step_us']} μs   已冻结模型并导出公式"
                else:
                    text = f"{result['training_step_us']} → {result['evaluation_step_us']} μs"
                    for key, label in [('one_step', '单步'), ('feedback', '递推')]:
                        r = result[key]
                        text += f"\n{label}   X 错 {r['x_errors']} 次（误 {r['false_on']}，漏 {r['false_off']}）   S 错 {r['s_errors']} 次"
                status.set(text+'\n'+str(out))
            except Exception as exc:
                status.set('未完成，请核对输入和输出位置。')
                messagebox.showerror('任务未完成', str(exc))
        done()
    buttons = []
    for label, action in [('从训练轨迹搜索并导出', 'fit'), ('镜像训练并导出（实验，需独立验证）', 'mirror'),
                          ('同一步长回放', 'check'), ('跨步长验证', 'cross')]:
        b = ttk.Button(panel, text=label, command=lambda a=action: start(a))
        b.pack(fill='x', pady=4)
        buttons.append(b)
    ttk.Label(panel, textvariable=status, wraplength=520, justify='left').pack(anchor='w', pady=16)
    window.mainloop()
    executor.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action')
    p = sub.add_parser('fit')
    p.add_argument('train', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--seed', type=int, default=97)
    p.add_argument('--mirror', action='store_true', help='Include signed mirror trajectories with separate excitation phases.')
    for key in ['check', 'cross']:
        p = sub.add_parser(key)
        p.add_argument('fit', type=Path)
        p.add_argument('output', type=Path)
        p.add_argument('targets', type=Path, nargs='+')
    args = parser.parse_args(argv)
    if args.action is None:
        return gui()
    if args.action == 'fit':
        result = train(args.train, args.output, args.seed, mirror=args.mirror)
    else:
        result = evaluate(args.fit, args.targets, args.output, args.action == 'cross')
    if sys.stdout is not None:
        print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    sys.addaudithook(guard)
    main()
