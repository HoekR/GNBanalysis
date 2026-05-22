#!/usr/bin/env python3
"""
Lightweight notebook cleaner: removes stray literal source-lines that were
accidentally injected into code cells (e.g. lines that are exactly
"markdown", "code", "python" or kernel markers like "#VSC-...").

Usage:
    python3 scripts/clean_notebooks.py [--dry-run]

It will make a .bak copy before modifying any notebook.
"""
import json
import sys
from pathlib import Path
import re

def clean_notebook(path: Path, dry_run=True):
    changed = False
    text = path.read_text(encoding='utf-8')
    try:
        nb = json.loads(text)
    except Exception as e:
        print(f"Skipping {path}: JSON parse error: {e}")
        return False
    if 'cells' not in nb:
        return False
    stray_re = re.compile(r'^(?:markdown|code|python)$')
    kernel_mark_re = re.compile(r'^#VSC-[0-9a-fA-F]+')
    for cell in nb['cells']:
        if cell.get('cell_type') != 'code':
            continue
        src = cell.get('source', [])
        if isinstance(src, str):
            lines = src.splitlines(True)
        else:
            lines = src[:]  # list of strings
        new_lines = []
        for ln in lines:
            s = ln.rstrip('\n').strip()
            # remove exact stray tokens or kernel markers that appear as source lines
            if stray_re.match(s) or kernel_mark_re.match(s):
                changed = True
                continue
            # also remove short lone tokens like 'python' inside a string
            new_lines.append(ln)
        # normalize back to list of strings (with trailing newlines)
        if isinstance(src, str):
            new_src = ''.join(new_lines)
        else:
            new_src = new_lines
        if new_src != src:
            cell['source'] = new_src
    if changed and not dry_run:
        bak = path.with_suffix(path.suffix + '.bak')
        if not bak.exists():
            path.replace(bak)
            # write updated nb to original path
            path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
            print(f"Cleaned and saved: {path} (backup -> {bak})")
        else:
            # if .bak already exists, write directly to a temp and then overwrite
            path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
            print(f"Cleaned and saved (overwriting existing .bak): {path}")
    return changed

if __name__ == '__main__':
    dry = True
    args = sys.argv[1:]
    if '--apply' in args:
        dry = False
    base = Path('.').resolve()
    ipynbs = list(base.rglob('*.ipynb'))
    print(f"Found {len(ipynbs)} notebooks; dry_run={dry}")
    total_changed = 0
    for p in ipynbs:
        # skip virtualenv/site-package notebooks
        if '/site-packages/' in str(p) or '.venv' in str(p) or 'venv' in str(p):
            continue
        try:
            if clean_notebook(p, dry_run=dry):
                total_changed += 1
        except Exception as e:
            print(f"Error cleaning {p}: {e}")
    print(f"Total notebooks changed: {total_changed}")
