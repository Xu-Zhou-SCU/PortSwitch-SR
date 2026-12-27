"""Offline split-bus research preview. Fit and replay are separate actions."""
import argparse
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import queue
import sys
import threading

if not getattr(sys, 'frozen', False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from portswitch_sr.mirror import reversal
from portswitch_sr.physics import Trace
from portswitch_sr.port_law import _fields, _network, predict, search, step


def infer_symmetry(data):
    """Find an involution preserving the voltage subspace and negating its current dual."""
    n = len(data.channels)
    if n > 8 or not {'Udcp1_prev', 'Udcn1_prev', 'io_prev', 'vfvd'}.issubset(data.names):
        raise ValueError('仅支持双母线单交流端口轨迹。请检查输入列和通道数量。')
    rails, v, current, *_ = _fields(data.X, data.names, n)
    i = np.column_stack([data.X[:, data.names.index(f'ice{j+1}_prev')] for j in range(n)])
    net = _network(rails, v, i, current)
    N, H, w = (np.asarray(net[k]) for k in ('N', 'H', 'w'))
    P, W = N @ N.T, N @ w
    ids = np.arange(n)
    gated = np.array([f'G{j+1}' in data.names for j in ids])
    matches = []
    for perm in permutations(range(n)):
        p = np.array(perm)
        if not (np.array_equal(p[p], ids) and np.array_equal(gated[p], gated)):
            continue
        if all(np.allclose(a, b, rtol=1e-8, atol=1e-9) for a, b in
               [(P[p][:, p], P), (H[::-1][:, p], H), (W[p], -W)]):
            matches.append((p+1).tolist())
    if len(matches) != 1:
        raise ValueError('无法唯一识别镜像关系。请检查训练轨迹的端口方向和激励。')
    return [dict(channels=matches[0], reverse=['io'], ports=dict(Udcp1='Udcn1', Udcn1='Udcp1'))]


def write(path, obj):
    with path.open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False)


def fit_file(source, out, native=False, relative=False, balance=False, boundary=False, packed=False,
             edge=False, resolution=False):
    data = Trace.read(source)
    model = search(data, infer_symmetry(data), relative=relative,
                   balance='signed' if balance else None, boundary='joint' if boundary else None)
    if edge:
        from portswitch_sr.port_edge import calibrate
        model = calibrate(model, data, 'guard')
    if resolution:
        from portswitch_sr.port_resolution import attach
        model = attach(model, 'reciprocal')
    if native:
        from portswitch_sr.port_law_c import export
        code = export(model, packed=packed)
    out.mkdir(parents=True, exist_ok=False)
    write(out/'model.json', model)
    if native:
        with (out/'port_step.c').open('x', encoding='ascii', newline='\n') as f:
            f.write(code)
        write(out/'columns.json', dict(inputs=model['names'], outputs=model['channels'],
                                       states={'off': 0, 'diode': 1, 'igbt': 2},
                                       seconds=model['step'], model_sha256=hashlib.sha256(
                                           (out/'model.json').read_bytes()).hexdigest(),
                                       source_sha256=hashlib.sha256(code.encode('ascii')).hexdigest()))
    digest = hashlib.sha256((out/'model.json').read_bytes()).hexdigest()
    b, a, c, d, e = model['law']
    lines = [
        ('PortSwitch-SR Lab 56' if resolution else 'PortSwitch-SR Lab 55' if edge else 'PortSwitch-SR Lab 53' if packed else
         'PortSwitch-SR Lab 52' if boundary else 'PortSwitch-SR Lab 51' if balance else
         'PortSwitch-SR Lab 50' if relative else 'PortSwitch-SR Lab 48') +
        ' | calibration interval (s) = '+str(model['step']),
        ('Uprev = internal voltage difference with minimum sum of absolute drops (average ties)'
         if balance else 'U = (P - sum(V[path]) - N + sum(V[mirror(path)]))/2'),
        'path (zero-based) = '+str(model['network']['path']),
        'J = I - G*U',
        f'J[k] = ({b}) U[k] + ({a}) J[k-1] + ({c}) U[k-1] + ({d}) J[k-2] + ({e}) U[k-2] + correction',
        'reverse correction = '+json.dumps(model['correction']),
        'G is observed from completed samples. U[k] is solved internally.',
        'The complete model includes the network, state inequalities, observer and step conversion.',
        'Use model.json with this version of the application for inference.',
        'SHA256 '+digest]
    if balance:
        lines.extend(['schema = '+model['schema'], 'observer = '+json.dumps(model['balance']),
                      'Iprev = mean(measured current, sum(weight * (I[j] - I[k])))',
                      'Limit previous voltage adjustment by causal loop disagreement.',
                      'Preserve signed zeros of branch voltages and currents.',
                      'Calibration scores below precede observer attachment.'])
    if packed:
        lines.extend(['Paired C export with portable fallback. Compile without fast-math or contraction.',
                      'GCC: -std=c99 -O2 -ffp-contract=off. Add -DPS_FORCE_SCALAR for portable checks.'])
    if boundary:
        lines.extend(['boundary = '+json.dumps(model['boundary']),
                      'Reconstruct rails from path drops plus Uprev or minus Uprev.',
                      'Use a smaller voltage radius to constrain the older dynamic current.',
                      'For Iprev * Uprev > 0 and G = 0, add to the current memory:',
                      'gains[gate_changed] * Iprev * (dt / calibration interval)^2.',
                      'Other corrections below use their own guards.'])
    if edge:
        lines.extend(['edge residual = '+json.dumps(model['edge']),
                      'z = Iprev - b(dt)*Uprev - previous raw memory',
                      'Gates must hold after a completed change, with no shunt at either observation.',
                      'If reverse margin exceeds loop radius and abs(z) <= 0.001*signal,',
                      'add gain*z to the current solve only. Keep observer history unchanged.'])
        if resolution:
            lines.extend(['resolution = '+model['resolution'],
                          'Track peak relative disagreement in current balance (eta) and voltage loops (rho).',
                          'If eta^2 > max(rho,epsilon), project device-law currents from measured voltages.',
                          'If rho^2 > max(eta,epsilon), invert device laws on measured currents before estimating U.',
                          'Use both current signs to resolve paired zero voltages on a held zero-drop path.',
                          'E_h = |a| E_I + |c| E_U + |d| older_E_I + |e| older_E_U',
                          'Before multiplying by gain, replace z by sign(z)*max(0,|z|-E_I-|b| E_U-previous_E_h).',
                          'Use original precision. Rounding both sensors can exceed the error limit.'])
        else:
            lines.append('Use original precision. Reduced-precision transfer can be worse than Lab 53.')
    if relative:
        lines.extend(['selection = '+json.dumps(model['selection']),
                      'calibration scores = '+json.dumps(model['training'])])
        if model['correction']:
            basis = model['correction'].get('basis', 'voltage')
            scale = {'voltage': '1', 'current': 'abs(Iprev)', 'memory': 'abs(Iprev - h)'}[basis]
            lines.extend(['h = uncorrected current memory at actual step',
                          'm = maximum reverse excess voltage among previously driven channels',
                          'When gates hold, m > 0 and G = 0, use held slope unless previous gates changed.',
                          'After that change, choose low when m <= cut * '+scale+', high otherwise.',
                          'correction = slope * Iprev * (dt / calibration interval)^2, zero outside guard'])
    with (out/'law.txt').open('x', encoding='utf8') as f:
        f.write('\n'.join(lines)+'\n')
    extra = '、port_step.c 和 columns.json' if native else ''
    return f"已生成 model.json 和 law.txt{extra}。镜像配对后共 {model['paired_rows']:,} 行。"


def evaluate(model_file, source, out):
    raw = model_file.read_bytes()
    model = json.loads(raw)
    trace = Trace.read(source)
    if model['names'] != trace.names or model['channels'] != trace.channels or trace.time is None:
        raise ValueError('请核对模型、轨迹列顺序与时间轴。')
    idx, sign, flip = reversal(trace.names, trace.channels, model['symmetries'])
    y = np.empty_like(trace.y)
    groups = []
    for g in np.unique(trace.group):
        k = trace.group == g
        x = trace.X[k]
        dt = step(trace.time[k])
        z = predict(model, x, dt)
        mirrored = predict(model, x[:, idx]*sign, dt)[:, flip]
        history = x.copy()
        for j in range(len(flip)):
            history[1:, trace.names.index(f's{j+1}_prev')] = z[:-1, j]
        feedback = predict(model, history, dt)
        reverse_feedback = predict(model, history[:, idx]*sign, dt)[:, flip]
        if any(not np.array_equal(z, trial) for trial in (mirrored, feedback, reverse_feedback)):
            raise ValueError('镜像映回或状态递推不一致。')
        truth = trace.y[k]
        y[k] = z
        groups.append(dict(group=g.item(), seconds=dt, decisions=z.size,
                           false_on=int(((z > 0) & (truth == 0)).sum()),
                           false_off=int(((z == 0) & (truth > 0)).sum()),
                           s_errors=int((z != truth).sum())))
    totals = {key: sum(row[key] for row in groups)
              for key in ('decisions', 'false_on', 'false_off', 's_errors')}
    xerr = totals['false_on'] + totals['false_off']
    out.mkdir(parents=True, exist_ok=False)
    with (out/'states.npy').open('xb') as f:
        np.save(f, y)
    write(out/'report.json', dict(model_sha256=hashlib.sha256(raw).hexdigest(),
                                  groups=groups, x_errors=xerr, mirror_equal=True,
                                  feedback_equal=True, **totals))
    return (f"{totals['decisions']:,} 次判断　X 错 {xerr:,} 次（误通 {totals['false_on']:,}，"
            f"漏通 {totals['false_off']:,}）　S 错 {totals['s_errors']:,} 次。镜像映回与递推一致。")


def window(native=False, relative=False, balance=False, boundary=False, packed=False, edge=False, resolution=False):
    import tkinter as tk
    from tkinter import filedialog, ttk
    from datetime import datetime

    root = tk.Tk()
    root.title('PortSwitch-SR · 端口对偶研究预览 56' if resolution else
               'PortSwitch-SR · 换流后修正研究预览 55' if edge else
               'PortSwitch-SR · 并行判别研究预览 53' if packed else
               'PortSwitch-SR · 导通边界研究预览 52' if boundary else
               'PortSwitch-SR · 端口重构研究预览 51' if balance else
               'PortSwitch-SR · 相对裕量研究预览 50' if relative else
               'PortSwitch-SR · 逐拍导出研究预览 49' if native else 'PortSwitch-SR · 端口推断研究预览 48')
    box = ttk.Frame(root, padding=24)
    box.pack(expand=True, fill='both')
    ttk.Label(box, text='双母线开关状态推断', font=('Microsoft YaHei UI', 17, 'bold')).pack(anchor='w')
    ttk.Label(box, text='NPC、TNPC、ANPC   ·   自动识别镜像   ·   本地离线运行').pack(anchor='w', pady=(4, 18))
    status = tk.StringVar(value='选择包含时间轴的训练 NPZ。回放时可使用另一仿真步长的完整 NPZ。')
    completed = queue.Queue()
    folder = None

    def start(train):
        nonlocal folder
        model = None
        if not train:
            model = filedialog.askopenfilename(title='选择冻结模型', filetypes=[('模型', '*.json')])
            if not model:
                return
        source = filedialog.askopenfilename(title='选择训练轨迹' if train else '选择回放轨迹',
                                            filetypes=[('轨迹', '*.npz')])
        if not source:
            return
        parent = filedialog.askdirectory(title='选择保存位置，将自动新建结果文件夹')
        if not parent:
            return
        folder = Path(parent)/datetime.now().strftime('PortSwitch-%Y%m%d-%H%M%S-%f')
        for button in buttons:
            button.configure(state='disabled')
        bar.start(12)
        status.set('正在搜索镜像配对模型…' if train else '正在核对步长、镜像和状态递推…')

        def work():
            try:
                msg = (fit_file(Path(source), folder, native, relative, balance, boundary, packed, edge, resolution) if train else
                       evaluate(Path(model), Path(source), folder))
                completed.put((True, msg))
            except Exception as exc:
                completed.put((False, str(exc)))
        threading.Thread(target=work).start()
        root.after(100, finish)

    def finish():
        try:
            ok, message = completed.get_nowait()
        except queue.Empty:
            root.after(100, finish)
            return
        bar.stop()
        status.set(message if ok else '未完成，请检查输入。'+message)
        for b in buttons[:2]:
            b.configure(state='normal')
        if ok:
            buttons[-1].configure(state='normal')

    controls = ttk.Frame(box)
    controls.pack(fill='x')
    buttons = []
    for label, fn in [('搜索并导出 C99' if native else '搜索并冻结模型', lambda: start(True)), ('用冻结模型回放', lambda: start(False)),
                      ('打开结果目录', lambda: os.startfile(folder))]:
        btn = ttk.Button(controls, text=label, command=fn, padding=(12, 8))
        btn.pack(side='left', padx=(0, 9))
        buttons.append(btn)
    buttons[-1].configure(state='disabled')
    bar = ttk.Progressbar(box, mode='indeterminate', length=540)
    bar.pack(fill='x', pady=16)
    ttk.Label(box, textvariable=status, wraplength=540, justify='left').pack(anchor='w')
    ttk.Separator(box).pack(fill='x', pady=15)
    ttk.Label(box, text='研究预览  ·  回放使用历史电气量  ·  尚未完成闭环验证').pack(anchor='w')
    if resolution:
        ttk.Label(box, text='请保留原始精度和正负零。电压、电流同时舍入时仍可能超限。').pack(anchor='w')
        ttk.Label(box, text='程序依据电流平衡与电压回路的一致性重构端口量。').pack(anchor='w')
    elif edge:
        ttk.Label(box, text='仅建议使用原始精度。半精度及四位有效数字下，跨步长误差高于 Lab 53。',
                  wraplength=540).pack(anchor='w')
        ttk.Label(box, text='回放使用同一冻结模型。导出的 C 支持双精度并行计算。').pack(anchor='w')
    elif packed:
        ttk.Label(box, text='导出的 C 支持 SSE2 双精度并行判别。界面回放仍用原算法。').pack(anchor='w')
    if balance and not edge:
        ttk.Label(box, text='建议使用原始精度并保留正负零。低精度下仍有整组错误超限。').pack(anchor='w')
    elif relative and not edge:
        ttk.Label(box, text='请保留原始输入精度。半精度和四位有效数字下的错误次数超限。').pack(anchor='w')
    root.mainloop()


def main(native=False, relative=False, balance=False, boundary=False, packed=False, edge=False, resolution=False):
    if len(sys.argv) == 1:
        window(native, relative, balance, boundary, packed, edge, resolution)
    else:
        parser = argparse.ArgumentParser()
        commands = parser.add_subparsers(dest='action', required=True)
        train = commands.add_parser('fit')
        train.add_argument('source', type=Path)
        train.add_argument('output', type=Path)
        check = commands.add_parser('evaluate')
        check.add_argument('model', type=Path)
        check.add_argument('source', type=Path)
        check.add_argument('output', type=Path)
        args = parser.parse_args()
        if args.action == 'fit':
            fit_file(args.source, args.output, native, relative, balance, boundary, packed, edge, resolution)
        else:
            evaluate(args.model, args.source, args.output)


if __name__ == '__main__':
    main()
