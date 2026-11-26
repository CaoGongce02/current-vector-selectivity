"""Verify and assemble the matching V20 Software and Data archives."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_archive(root):
    manifest = json.loads((root/'ARCHIVE_CONTENTS.json').read_text(encoding='utf-8'))
    expected = {item['path']: item for item in manifest['files']}
    actual = {p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file() and p != root/'ARCHIVE_CONTENTS.json'}
    if set(expected) != set(actual):
        raise RuntimeError('archive membership mismatch')
    for name, item in expected.items():
        if sha(actual[name]) != item['sha256'] or actual[name].stat().st_size != item['bytes']:
            raise RuntimeError(f'archive hash mismatch: {name}')


def run_combined(software, data, contract, combined):
    if combined.exists():
        raise RuntimeError('materialization target already exists; refusing to overwrite')
    combined.mkdir(parents=True)
    for item in contract['files']:
        if item['partition'] not in ('software','data'):
            raise RuntimeError('invalid partition')
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise RuntimeError('invalid payload path')
        source = (software if item['partition'] == 'software' else data)/'payload'/relative
        if sha(source) != item['sha256'] or source.stat().st_size != item['bytes']:
            raise RuntimeError(f'payload mismatch: {relative}')
        target = combined/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    result = subprocess.run([sys.executable, '-B', 'verify_release.py'], cwd=combined,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    if result.returncode:
        raise RuntimeError(result.stdout+'\n'+result.stderr)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--materialize', type=Path, help='keep an assembled copy in a new directory after validation')
    args = parser.parse_args()
    software = Path(__file__).resolve().parent
    data = args.data_root.resolve()
    verify_archive(software)
    verify_archive(data)
    contract = json.loads((software/'SPLIT_CONTRACT.json').read_text(encoding='utf-8'))
    if contract != json.loads((data/'SPLIT_CONTRACT.json').read_text(encoding='utf-8')):
        raise RuntimeError('Software/Data version mismatch')
    for name, root in [('software',software),('data',data)]:
        actual = {p.relative_to(root/'payload').as_posix() for p in (root/'payload').rglob('*') if p.is_file()}
        expected = {r['path'] for r in contract['files'] if r['partition'] == name}
        if actual != expected:
            raise RuntimeError(f'{name} payload membership mismatch')
    if args.materialize:
        status = run_combined(software,data,contract,args.materialize.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix='camera_ready_combined_') as temporary:
            status = run_combined(software,data,contract,Path(temporary)/'artifact')
    print(json.dumps({'status':'PASS', 'combined_files':contract['combined_files'],
                      'software_files':contract['software_files'], 'data_files':contract['data_files'],
                      'combined_verifier':status, 'model_forwards_in_this_verification':0}, indent=2))


if __name__ == '__main__':
    main()
