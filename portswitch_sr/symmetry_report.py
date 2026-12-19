"""Read-only presentation for audit_symmetry. Uses trusted, in-memory audit results."""
import csv
from html import escape
import math
from pathlib import Path

COUNTS = ('labels', 'on', 'diode', 'igbt', 'x_diff', 's_diff', 'x_errors', 's_errors')
METRICS = ('labels', 'x_diff', 's_diff', 'x_errors', 's_errors')


def _require(ok):
    if not ok:
        raise ValueError('对偶核验数据不完整或互相矛盾，无法生成结论。')


def _counts(row, total):
    _require(isinstance(row, dict) and row.get('labels') == total)
    _require(all(type(row.get(k)) is int and 0 <= row[k] <= total for k in COUNTS))
    _require(row['diode'] + row['igbt'] == row['on'])
    for suffix in ('_diff', '_errors'):
        _require(row['x'+suffix] <= row['s'+suffix])


def _identity(r):
    return (r['channels'] == list(range(1, len(r['channels'])+1))
            and not r['reverse'] and all(k == v for k, v in r['ports'].items()))


def _check(data, bundle):
    n = data.get('rows')
    groups = data.get('groups')
    ts = data.get('candidates')
    _require(type(n) is int and type(groups) is int and 0 < groups <= n)
    _require(isinstance(data.get('rejected'), list) and isinstance(ts, list) and 1 <= len(ts) <= 48)
    _require(isinstance(ts[0], dict) and isinstance(ts[0].get('channels'), list))
    m = len(ts[0]['channels'])
    _require(2 <= m <= 6)
    keys = [f'S{i+1}' for i in range(m)]
    seen = set()
    oriented = 'oriented' in ts[0]
    _require(bundle != 'VSC' or oriented)
    for r in ts:
        _require(isinstance(r, dict) and isinstance(r.get('channels'), list))
        ch = r['channels']
        _require(all(type(x) is int for x in ch) and sorted(ch) == list(range(1, m+1)))
        p, rev = r.get('ports'), r.get('reverse')
        _require(isinstance(p, dict) and isinstance(rev, list))
        _require(all(isinstance(k, str) for k in [*p, *p.values(), *rev]))
        _require(sorted(p) == sorted(p.values()) and len(set(rev)) == len(rev))
        signature = (tuple(ch), tuple(sorted(p.items())), tuple(sorted(rev)))
        _require(signature not in seen and oriented == ('oriented' in r))
        seen.add(signature)
        for a in ([r, r['oriented']] if oriented else [r]):
            _counts(a, m*n)
            bc = a.get('by_channel')
            _require(isinstance(bc, dict) and set(bc) == set(keys))
            for k in keys:
                _counts(bc[k], n)
                _require(all(bc[k][q] == ts[0]['by_channel'][k][q] for q in ('on', 'diode', 'igbt')))
            _require(all(sum(bc[k][q] for k in keys) == a[q] for q in COUNTS))
        if oriented:
            a = r['oriented']
            sign, det, changes = (a.get(k) for k in ('orientation', 'determinant', 'changed_coefficients'))
            _require(type(sign) is int and sign in (-1, 1) and a.get('channels') == ch)
            _require(type(det) in (int, float) and math.isclose(det, sign, abs_tol=1e-7))
            _require(type(changes) is int and changes >= 0 and (changes > 0) == (sign < 0))
            _require(sign < 0 or r['by_channel'] == a['by_channel'])
            _require(not _identity(r) or sign > 0)
    baseline = [r for r in ts if _identity(r)]
    _require(len(baseline) == 1 and baseline[0]['s_diff'] == 0)
    return baseline[0], [r for r in ts if not _identity(r)]


def _agreement(rows):
    if not rows:
        return '无非恒等候选'
    return '，'.join(f'{k.upper()} {sum(r[k+"_diff"] == 0 for r in rows)}/{len(rows)}'
                    for k in ('x', 's'))


def _summary(base, others):
    text = '非恒等换位与原模型一致　直接 ' + _agreement(others)
    if others and 'oriented' in base:
        text += '　相序校正后 ' + _agreement([r['oriented'] for r in others])
    return text


CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f5f8fa;color:#16354b;font:15px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1100px;margin:auto;padding:2em 4%}h1{font-size:1.65em;margin:.25em 0}
h2,.label{font-size:1.05em;margin:.45em 0}h2{margin-top:1.7em}p{margin:.55em 0}
.label{color:#007464;font-weight:700}section,details{margin:.75em 0;padding:1em;background:white;
border:1px solid #d3e1e7;border-radius:8px}section{border-left:5px solid #007464}
summary{cursor:pointer;color:#075685;font-weight:bold}.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;background:white}
td,th{text-align:right;padding:.47em .73em;font-variant-numeric:tabular-nums;
border-bottom:1px solid #d9e4ea}th{background:#e4edf3}th:first-child,td:first-child{text-align:left}
.group{border-top:2px solid #aabeca}.different{color:#914000;background:#fff2df;font-weight:bold}
a{color:#075685}small{color:#405c6f;font-size:.9em}
@media print{main{max-width:none;padding:0}body{font-size:10pt}.scroll{overflow:visible}}
"""


def _table(head, rows):
    yield '<div class="scroll"><table><thead><tr>'
    for col in [*head, '判定数', 'X 差异', 'S 差异', 'X 错误', 'S 错误']:
        yield f'<th scope="col">{col}</th>'
    yield '</tr></thead><tbody>'
    for labels, r, start in rows:
        yield '<tr class="group">' if start else '<tr>'
        yield ''.join(f'<td>{label}</td>' for label in labels)
        for k in METRICS:
            cls = ' class="different"' if r[k] and k.endswith('_diff') else ''
            yield f'<td{cls}>{r[k]:,}</td>'
        yield '</tr>'
    yield '</tbody></table></div>'


def _variants(r):
    yield '直接', r
    if 'oriented' in r:
        yield '相序校正', r['oriented']


def _render(base, others, data, bundle, summary, csv_rows):
    name = escape(str(bundle or '自定义模型'))
    yield ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>{name} · 对偶核验</title><style>{CSS}</style><body><main>'
           '<div class="label">PortSwitch-SR　/　单步核验</div>'
           f'<h1>{name} · 对偶换位</h1>')
    yield (f'<p>{data["groups"]} 组 · {data["rows"]:,} 行 · 每种换位 {base["labels"]:,} 次器件判定。'
           f'电压与电流约束筛除 {len(data["rejected"]):,} 种换位，恒等变换单列。</p>'
           f'<section><strong>{summary}</strong>'
           f'<p>原模型对输入标签的错误数为 X {base["x_errors"]:,}，S {base["s_errors"]:,}。'
           '预测相同不代表准确。结论仅限本次输入的单步样本，不能据此推断闭环表现或泛化能力。</p></section>')
    yield ('<p><b>X</b> 判断通断，<b>S</b> 还区分二极管和 IGBT。'
           '差异按原模型预测计，错误按输入标签计。S 差异减去 X 差异即双方均导通但路径不同的次数。</p>')
    if 'oriented' in base:
        yield ('<p>按模态变换矩阵 R 的行列式判断方向。+1 保持 J，−1 使用 −J。'
               '端口电流取反单独列出，不用于判断模态方向。</p>')
    else:
        yield '<p>未提供模态校准结果，仅列直接换位。</p>'
    yield '<h2>换位结果</h2><p>顺序中第 j 个数表示位置 j 读取的源通道。输出已还原至原器件顺序。</p>'
    table = []
    detail = []
    for i, r in enumerate([base]+others):
        source = ' '.join(map(str, r['channels']))
        title = f'#{i:02d}　{source}' if i else '恒等 · 原模型'
        sign = r.get('oriented', {}).get('orientation')
        label = {None: '未校准', 1: '+1', -1: '−1'}[sign]
        ports = '，'.join(f'{k} ← {v}' for k, v in sorted(r['ports'].items())) or '不变'
        rev = '，'.join(r['reverse']) or '无'
        lines = []
        for method, a in _variants(r):
            if not i and a is not r:
                continue
            table.append(([f'<a href="#r{i}">{title}</a>', label, method], a, a is r))
            for channel, c in sorted(a['by_channel'].items()):
                lines.append(([channel, method], c, channel == 'S1'))
                csv_rows.append([i, source, sign, method, channel, *(c[k] for k in METRICS)])
        detail.append(f'<details id="r{i}"><summary>{title}　·　电流取反 {escape(rev)}</summary>'
                      f'<p>端口映射　{escape(ports)}</p>')
        if sign is not None:
            detail.append(f'<p>模态方向 {label}，改变 {r["oriented"]["changed_coefficients"]} 个系数。</p>')
        detail.extend(_table(['器件', '方法'], lines))
        detail.append('</details>')
    yield from _table(['编号与通道顺序', '模态方向', '方法'], table)
    yield '<h2>逐器件核验</h2><p>展开查看端口与器件。电流取反作用在端口映射之后的各历史时刻。</p>'
    yield from detail
    if 'conduction' in base:
        yield ('<p>逐工况误导通、漏导通、修复和新增见 symmetry_groups.csv。'
               '全部工况和器件合计后，X 错误 0 项为零错，1–9 项为容差内，10 项起超限。</p>')
    yield '<small>原始记录见 symmetry.json，逐器件计数见 symmetry.csv。</small></main></body></html>'


def _group_details(base, others, groups):
    fields = ('labels', 'baseline_x_errors', 'false_on', 'false_off', 'fixed', 'regressed')
    result = []
    for i, r in enumerate([base]+others):
        for method, a in _variants(r):
            if not i and a is not r:
                continue
            counts = a.get('conduction', {})
            rows = counts.get('by_group', {})
            _require(len(rows) == groups and rows.keys() == base['conduction']['by_group'].keys())
            total = dict.fromkeys(fields, 0)
            for group, detail in rows.items():
                _require(detail['by_channel'].keys() == a['by_channel'].keys())
                for device, item in detail['by_channel'].items():
                    _require(all(type(item.get(k)) is int and 0 <= item[k] <= item['labels']
                                 for k in fields))
                    before = item['baseline_x_errors']
                    after = item['false_on'] + item['false_off']
                    _require(item['labels'] > 0 and item['fixed'] <= before and
                             item['regressed'] <= item['labels'] - before and
                             before - item['fixed'] + item['regressed'] == after == item['x_errors'])
                    for key in fields:
                        total[key] += item[key]
                    # Prefix user-supplied group IDs to keep CSV cells textual.
                    result.append([i, method, 'group=' + group, device, *(item[k] for k in fields)])
            _require(all(total[k] == counts[k] for k in fields))
            _require(total['labels'] == a['labels'] and total['baseline_x_errors'] == base['x_errors'])
            _require(total['false_on'] + total['false_off'] == a['x_errors'])
            _require(total['fixed'] + total['regressed'] == a['x_diff'])
    return [['id', 'method', 'group', 'channel', *fields]] + result


def _step_note(result):
    checked = result.get('step_checked')
    step = result.get('nominal_step_us')
    if checked is None:
        return '未记录步长核验结果'
    _require(type(checked) is bool)
    if step is None:
        _require(not checked)
        return '未指定标称步长，步长未核验'
    _require(type(step) in (int, float) and math.isfinite(step) and step > 0)
    if checked:
        return f'步长已核验 {step:g} μs'
    return f'缺少时间戳，步长未核验（标称 {step:g} μs）'


def write_report(folder, result, bundle=None):
    """Add a local report to a new audit directory and return the desktop status text."""
    base, others = _check(result, bundle)
    summary = _step_note(result) + '　·　' + _summary(base, others)
    rows = []
    html = list(_render(base, others, result, bundle, summary, rows))
    folder = Path(folder)
    out, table = folder/'symmetry.html', folder/'symmetry.csv'
    detail = folder/'symmetry_groups.csv'
    group_rows = _group_details(base, others, result['groups']) if 'conduction' in base else []
    if out.exists() or table.exists() or (group_rows and detail.exists()):
        raise FileExistsError('对偶核验报告已存在。')
    with table.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'channels', 'orientation', 'method', 'channel', *METRICS])
        writer.writerows(rows)
    if group_rows:
        with detail.open('x', encoding='utf-8-sig', newline='') as f:
            csv.writer(f).writerows(group_rows)
    with out.open('x', encoding='utf-8') as f:
        f.write('\n'.join(html)+'\n')
    return summary+'　详见 symmetry.html'
