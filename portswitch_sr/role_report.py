"""Offline role-template reports for a supplied model and signed role group."""
from html import escape
import json
from pathlib import Path

from .export import _graph
from .role_templates import role_templates


def make_report(model, roles, name):
    """Compare two matching conventions on exactly the same graph."""
    strict = role_templates(model, roles)
    relaxed = role_templates(model, roles, commute=True, polarity=True)
    nodes, roots = _graph(model)
    assert strict['operators'] == relaxed['operators']
    # A compact expression listing lets readers trace every matching node.
    labels, sizes = [], []
    for index, (op, *args) in enumerate(nodes):
        if op == 'input':
            value = model['inputs'][args[0]]
            size = 0
        elif op == 'literal':
            value = args[0]
            size = 0
        else:
            value = op + '(' + ', '.join(
                labels[j] if nodes[j][0] in ('literal', 'input') else f'n{j}'
                for j in args) + ')'
            size = (1 << index)
            for j in args:
                size |= sizes[j]
        labels.append(value)
        sizes.append(size)
    return dict(name=name, channels=model['channels'], roles=roles, roots=roots,
                nodes=labels, sizes=[v.bit_count() for v in sizes],
                strict=strict, relaxed=relaxed)


def render(report):
    """Generate a self-contained, script-free report with local links."""
    def node(i):
        return f'<a href="#n{i}">n{i}</a>'

    def mapping(spec):
        order = ' '.join(f'{i}→{j}' for i, j in enumerate(spec['channels'], 1) if i != j)
        ports = ' '.join(f'{a}→{b}' for a, b in spec.get('ports', {}).items() if a != b)
        flips = ' '.join('−'+p for p in spec.get('reverse', spec.get('negate', [])))
        return escape('　'.join(v for v in (order, ports, flips) if v) or '原方向')

    def output(match):
        names = report['channels']
        return '、'.join(escape(names[m['source']-1]) + ' → ' +
                        escape(names[m['target']-1]) + f'（R{m["role"]}）'
                        for m in match['whole']) or '未发现可直接换位的完整输出'

    def families(m):
        items = []
        for f in sorted(m['families'], key=lambda x: -report['sizes'][x['node']]):
            j = f['node']
            dest = ' · '.join(node(v['node']) + f'（R{v["role"]}）' for v in f['variants'])
            items.append(f'<tr><td>{node(j)}　{escape(f["op"])}</td>'
                         f'<td>{report["sizes"][j]}</td><td>{dest}</td></tr>')
        return ('<table><thead><tr><th>代表节点</th><th>子图算子</th>'
                '<th>对应节点及置换</th></tr></thead><tbody>' +
                ''.join(items) + '</tbody></table>' if items else '<p>无成对节点。</p>')

    name = escape(report['name'])
    a, b = report['strict'], report['relaxed']
    maps = ''.join(f'<li><b>R{i}</b>　{mapping(r)}</li>' for i, r in enumerate(report['roles']))
    roots = '　'.join(escape(n)+' = '+node(k) for n, k in zip(report['channels'], report['roots']))
    listing = ''.join(f'<div id="n{i}">n{i} = {escape(v)}</div>' for i, v in enumerate(report['nodes']))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{name} · PortSwitch-SR 对偶分析</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:clamp(14px,4vw,48px);max-width:960px;background:#f5f8fa;color:#173349;font:16px/1.65 system-ui,sans-serif;overflow-wrap:anywhere}}
small,b,a{{color:#006c6d}}h1{{font-size:clamp(24px,4vw,36px);margin:.4em 0}}h2{{font-size:20px}}
article,section,details{{padding:16px;background:white;border:1px solid #dbe5eb;border-radius:12px;margin:12px 0}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(136px,1fr));gap:16px}}strong{{font-size:30px;display:block;color:#006c6d}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:7px;border-bottom:1px solid #deeaef;text-align:left;vertical-align:top}}th:first-child{{width:27%}}th:nth-child(2){{width:21%}}
li{{list-style:none;padding:.3em 0}}ul{{padding:0}}summary{{cursor:pointer;font-weight:bold}}code{{font-size:14px}}:target{{background:#ffe8b1;scroll-margin-top:20vh}}
</style><body id="top"><small>PortSwitch-SR　/　共享图</small><h1>{name} · 拓扑内的对称与对偶</h1>
<section><div>静态算子<strong>{a['operators']:,}</strong></div><div>严格角色引用<strong>{a['role_references']}</strong></div>
<div>放宽后角色引用<strong>{b['role_references']}</strong></div><div>严格模板数<strong>{a['template_count']:,}</strong></div></section>
<p>同一公式用于不同输入时，仍需逐次计算。每组有 n 个不同实例时只计 n−1 次角色引用。子图可以重叠，不能相加推算节省的运算量。</p>
<article><h2>整条输出能否直接换位</h2><p>严格匹配　{output(a)}</p><p>放宽匹配　{output(b)}</p>
<p>放宽时允许交换与、或的两个输入，并使用有限端口变量换向后的绝对值、符号比较和反向相减恒等式。此处只比较公式，未用轨迹测量 X 或 S 错误。</p></article>
<details><summary>查看 {len(report['roles'])} 种角色映射</summary>
<p>箭头表示原位置读取的新器件或端口。负号表示该源端口在所有历史步反向。未列出的位置保持不变。</p><ul>{maps}</ul></details>
<details open><summary>严格匹配 · {len(a['families'])} 组</summary><p>按子图算子数降序。点击编号查看节点，后退可回到原位置。</p>{families(a)}</details>
<details><summary>允许布尔交换和端口换向恒等式 · {len(b['families'])} 组</summary>{families(b)}</details>
<article><h2>共享图节点</h2><p>{roots}</p><p>neg 是小于零的判断。signbit 保留负零的符号。节点从 0 编号。</p>
<code>{listing}</code></article><a href="#top">回到概览 ↑</a></body></html>"""


def write_report(folder, model, roles, name):
    folder = Path(folder)
    result = make_report(model, roles, name)
    for filename, text in [('roles.html', render(result)),
                           ('roles.json', json.dumps(result, ensure_ascii=False, indent=2))]:
        with (folder/filename).open('x', encoding='utf8', newline='\n') as out:
            out.write(text + '\n')
    return result['strict']['role_references']
