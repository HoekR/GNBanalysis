"""Fix notebook kernelspecs to use a target kernel name.

This utility rewrites `metadata.kernelspec.name` and `metadata.kernelspec.display_name`
for notebooks found in the current directory (non-recursive) to the given kernel.

Usage:
  python republic_utils/fix_kernelspecs.py --kernel gensim_env
"""
from __future__ import annotations
import argparse
from pathlib import Path
import nbformat


def fix_notebook(p: Path, kernel_name: str, display_name: str | None = None) -> None:
    nb = nbformat.read(str(p), as_version=nbformat.NO_CONVERT)
    ks = nb.get('metadata', {}).get('kernelspec', {})
    if not ks or ks.get('name') == kernel_name:
        return
    nb.setdefault('metadata', {})
    nb['metadata']['kernelspec'] = {
        'name': kernel_name,
        'display_name': display_name or kernel_name,
        'language': ks.get('language', 'python')
    }
    backup = p.with_suffix(p.suffix + '.bak')
    p.replace(backup)
    nbformat.write(nb, str(p))
    print(f"Fixed kernelspec for {p} -> name={kernel_name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--kernel', default='gensim_env', help='Target kernel name')
    parser.add_argument('--path', default='.', help='Directory containing notebooks')
    args = parser.parse_args()

    p = Path(args.path)
    nbs = sorted(p.glob('*.ipynb'))
    if not nbs:
        print('No notebooks found in', p)
        return 1
    for nb in nbs:
        fix_notebook(nb, args.kernel)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
