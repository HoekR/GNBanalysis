#!/usr/bin/env python3
"""
Patch all .ipynb files under this repository to set kernelspec to gensim_env.

Usage:
    python scripts/patch_notebooks_kernelspec.py [root_path]

By default root_path is the repository root (script's parent directory's parent).
This script will skip obvious virtualenv or site-packages directories.
It is idempotent: it only writes files when a change is needed.
"""
import sys
import json
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
SKIP_PARTS = ['site-packages', '.venv', '.venv_bambi', '__pycache__']

def should_skip(p: Path):
    for part in p.parts:
        if part in SKIP_PARTS or any(sp in part for sp in SKIP_PARTS):
            return True
    return False

def patch_file(p: Path):
    try:
        text = p.read_text(encoding='utf-8')
        data = json.loads(text)
    except Exception as e:
        print(f'SKIP (not json): {p} ({e})')
        return
    meta = data.get('metadata', {})
    ks = meta.get('kernelspec', {})
    name = ks.get('name')
    display = ks.get('display_name')
    changed = False
    if name != 'gensim_env' or display != 'Python (gensim_env)':
        meta['kernelspec'] = {'name': 'gensim_env', 'display_name': 'Python (gensim_env)'}
        # ensure language_info is present
        if 'language_info' not in meta:
            meta['language_info'] = {'name': 'python'}
        data['metadata'] = meta
        changed = True
    if changed:
        p.write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'Patched: {p}')
    else:
        print(f'Unchanged: {p}')

def main():
    n=0
    for p in ROOT.rglob('*.ipynb'):
        if should_skip(p):
            print('Skipping (skip path):', p)
            continue
        patch_file(p)
        n+=1
    print(f'Done. Processed {n} notebooks under {ROOT}')

if __name__ == '__main__':
    main()
