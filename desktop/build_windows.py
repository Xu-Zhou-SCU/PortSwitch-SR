"""Build and smoke test a Windows x64 executable in a new directory."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64'):
        cli.error('Use x64 Python on Windows x64')
    here = Path(__file__).resolve().parent
    src = here.parent
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    stem = 'PortSwitch-SR-Windows-x64'
    app = out/(stem+'.exe')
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
    trainer = out/'trainer.zip'
    with zipfile.ZipFile(trainer, 'x', zipfile.ZIP_DEFLATED) as z:
        for path in sorted((src/'portswitch_sr').glob('*.py')):
            z.write(path, 'portswitch_sr/'+path.name)
    configs = []
    for name in ('tnpc', 'npc', 'anpc', 'vsc'):
        for prefix in ('series_current', 'support36'):
            configs.extend(['--add-data', str(src/'examples'/f'{prefix}_{name}.json')+':examples'])
    cmd = [sys.executable, '-m', 'PyInstaller', '--onefile', '--windowed',
           '--add-data', str(trainer)+':.', *configs, '--exclude-module', 'pysr',
           '--noupx', '--name', stem, '--paths', str(src), '--distpath', str(out),
           '--specpath', str(out), '--workpath', str(out/'build'),
           '--add-data', str(notices)+':.', '--add-data', str(here/'models17')+':models17',
           '--add-data', str(here/'vsc_calibration.json')+':.',
           '--add-data', str(here/'models26')+':models26',
           '--add-data', str(here/'endpoints')+':endpoints',
           '--add-data', str(here/'models24')+':models24',
           '--add-data', str(here/'models23')+':models23',
           '--add-data', str(here/'models22')+':models22',
           '--add-data', str(here/'role_maps.json')+':.',
           str(here/'portswitch_desktop.py')]
    subprocess.run(cmd, cwd=src, check=True)
    for mode in ('self', 'gui'):
        folder = out/(mode+'-check')
        subprocess.run([str(app), '--'+mode+'-test', str(folder)], cwd=out,
                       check=True, timeout=120)
        if not json.loads((folder/(mode+'_test.json')).read_bytes())['ok']:
            raise RuntimeError(mode+' test failed')
    for model in ('TNPC', 'NPC', 'ANPC', 'VSC', 'ANPC-41', 'ANPC-39', 'ANPC-26', 'NPC-890'):
        folder = {'NPC-890': 'models26', 'ANPC-26': 'models24',
                  'ANPC-39': 'models23', 'ANPC-41': 'models22'}.get(model, 'models17')
        export = out/('check-'+model)
        subprocess.run([str(app), '--export-bundled', model, str(export)],
                       cwd=out, check=True, timeout=120)
        if json.loads((export/'model.json').read_bytes()) != json.loads(
                (here/folder/(model+'.json')).read_bytes()):
            raise RuntimeError('Model round trip failed')
        report = json.loads((export/'roles.json').read_bytes())
        ops = json.loads((export/'operations.json').read_bytes())
        if (report['name'] != model or not (export/'roles.html').is_file()
                or report['strict']['operators'] != ops['factored']):
            raise RuntimeError('Missing or mismatched role report')
    checksum = sha256(app.read_bytes()).hexdigest()
    (out/'SHA256SUMS.txt').write_bytes((checksum+'  '+app.name+'\n').encode('ascii'))
    print(app.name, checksum)


if __name__ == '__main__':
    main()
