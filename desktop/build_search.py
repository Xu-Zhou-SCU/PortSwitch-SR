"""Build a model-free Windows x64 search executable in a new directory."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    version = cli.add_mutually_exclusive_group()
    version.add_argument('--port-lab', action='store_true', help='Build the split-bus research preview')
    version.add_argument('--port-stream', action='store_true', help='Build the C99 export preview')
    version.add_argument('--port-relative', action='store_true', help='Build the relative margin preview')
    version.add_argument('--port-balance', action='store_true', help='Build the dual port observer preview')
    version.add_argument('--port-packed', action='store_true', help='Build the paired streaming preview')
    version.add_argument('--port-edge', action='store_true', help='Build the gated residual research preview')
    version.add_argument('--port-resolution', action='store_true', help='Build the dual measurement research preview')
    version.add_argument('--port-boundary', action='store_true', help='Build the boundary calibration preview')
    args = cli.parse_args()
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64'):
        cli.error('Use x64 Python on Windows x64')
    here = Path(__file__).resolve().parent
    src = here.parent
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    stem = 'PortSwitch-SR-Lab48-x64' if args.port_lab else 'PortSwitch-SR-Search-x64'
    entry = here/('port_lab.py' if args.port_lab else 'reproduce.py')
    if args.port_stream:
        stem, entry = 'PortSwitch-SR-Lab49-x64', here/'port_stream.py'
    if args.port_relative:
        stem, entry = 'PortSwitch-SR-Lab50-x64', here/'port_relative.py'
    if args.port_balance:
        stem, entry = 'PortSwitch-SR-Lab51-x64', here/'port_balance_lab.py'
    if args.port_packed:
        stem, entry = 'PortSwitch-SR-Lab53-x64', here/'port_packed_lab.py'
    if args.port_edge:
        stem, entry = 'PortSwitch-SR-Lab55-x64', here/'port_edge_lab.py'
    if args.port_resolution:
        stem, entry = 'PortSwitch-SR-Lab56-x64', here/'port_resolution_lab.py'
    if args.port_boundary:
        stem, entry = 'PortSwitch-SR-Lab52-x64', here/'port_boundary_lab.py'
    app = out/stem/(stem+'.exe')
    notices = out/'NOTICES.txt'
    base = Path(sys.base_prefix)
    sources = [('PortSwitch-SR', src/'LICENSE'), ('Python', base/'LICENSE.txt')]
    sources.extend(('Tcl/Tk', p) for p in sorted((base/'tcl').glob('*/license.terms')))
    for name in ('numpy', 'pyinstaller', 'scipy'):
        dist = metadata.distribution(name)
        for f in dist.files:
            if '.dist-info/licenses/' in str(f) or (name == 'scipy' and 'LICENSE' in f.name):
                sources.append((name+' '+dist.version+' '+str(f), Path(dist.locate_file(f))))
    with notices.open('x', encoding='utf8') as handle:
        for label, p in sources:
            handle.write(label+'\n\n'+p.read_text(encoding='utf-8-sig')+'\n\n')
    configs = []
    if (args.port_lab or args.port_stream or args.port_relative or args.port_balance
            or args.port_boundary or args.port_packed or args.port_edge or args.port_resolution):
        configs.extend(['--exclude-module', 'scipy'])
    else:
        for name in ('tnpc', 'npc', 'anpc', 'vsc'):
            configs.extend(['--add-data', str(src/'examples'/f'support36_{name}.json')+':examples'])
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--onedir', '--windowed',
                    '--noupx', '--name', stem, '--paths', str(src), '--distpath', str(out),
                    '--specpath', str(out), '--workpath', str(out/'build'),
                    '--exclude-module', 'pysr', '--exclude-module', 'juliacall',
                    '--add-data', str(notices)+':.', *configs, str(entry)],
                   cwd=src, check=True)
    with (out/'SHA256SUMS.txt').open('x', encoding='ascii') as f:
        f.write(sha256(app.read_bytes()).hexdigest()+'  '+app.name+'\n')


if __name__ == '__main__':
    main()
