#!/usr/bin/env python3
"""
Patch notebooks to prepend a manifest-aware loader cell.

Usage: from the repo root run:
    python3 republic_utils/patch_notebooks.py

The script finds all `.ipynb` files in the repository root (not inside `data/`),
skips `001_PRP_calculations.ipynb`, and inserts a code cell at the top that
attempts to import `load_deputy_presence` and `load_delegate_names` from
`republic_utils.data_load`, falling back to path-based loading. The cell is idempotent
and will not be inserted if a cell containing the marker comment is already present.
"""
import json
import glob
import os
from pathlib import Path

NOTEBOOK_MARKER = "# MANIFEST_LOADER_CELL"
SKIP = {"001_PRP_calculations.ipynb"}

LOADER_SOURCE = '''# MANIFEST_LOADER_CELL
# Manifest-aware loader: prefers `republic_utils.data_load` then falls back to CSV/parquet paths
try:
    from republic_utils.data_load import load_deputy_presence, load_delegate_names
    presence = load_deputy_presence()
    meta = load_delegate_names()
    print('Loaded presence/meta via republic_utils.data_load')
except Exception as e:
    print('Loader import failed, falling back to path-based loading:', e)
    import os
    import pandas as pd
    DATA_DIR = 'data'
    pq = os.path.join(DATA_DIR, 'deputy_presence.parquet')
    csv = os.path.join(DATA_DIR, 'deputy_presence.csv')
    if os.path.exists(pq):
        presence = pd.read_parquet(pq)
        print(f'Loaded presence from {pq}')
    elif os.path.exists(csv):
        presence = pd.read_csv(csv, index_col=0)
        print(f'Loaded presence from {csv}')
    else:
        presence = None
    meta_path = os.path.join(DATA_DIR, 'delegate_names_df.csv')
    if os.path.exists(meta_path):
        meta = pd.read_csv(meta_path, dtype=str).fillna('')
        meta['deputy_id'] = meta['deputy_id'].astype(str)
        print(f'Loaded meta from {meta_path}')
    else:
        meta = None
'''


def patch_notebook(nb_path: Path) -> bool:
    """Return True if patched (cell added), False if skipped."""
    with nb_path.open('r', encoding='utf8') as f:
        nb = json.load(f)

    cells = nb.get('cells') or nb.get('worksheets') or []
    # check if marker exists in any existing code cell
    for c in cells:
        if c.get('cell_type') == 'code':
            src = ''.join(c.get('source', []) or [])
            if NOTEBOOK_MARKER in src:
                print(f'Skipping {nb_path.name}: marker already present')
                return False

    # build a new code cell object compatible with common notebook formats
    new_cell = {
        "cell_type": "code",
        "metadata": {"language": "python"},
        "source": [LOADER_SOURCE],
        "outputs": [],
        "execution_count": None,
    }

    # Prepend the new cell
    nb.setdefault('cells', nb.get('worksheets', []))
    nb['cells'] = [new_cell] + nb['cells']

    # write back
    with nb_path.open('w', encoding='utf8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f'Patched {nb_path.name}')
    return True


def main():
    root = Path('.').resolve()
    pattern = str(root / '*.ipynb')
    patched = 0
    for nbfile in glob.glob(pattern):
        name = os.path.basename(nbfile)
        if name in SKIP:
            print(f'Skipping {name} (explicit skip)')
            continue
        # avoid data/ and venv directories
        if '/data/' in nbfile or '/venv' in nbfile:
            continue
        try:
            if patch_notebook(Path(nbfile)):
                patched += 1
        except Exception as e:
            print(f'Failed to patch {nbfile}:', e)
    print(f'Done. Patched {patched} notebooks.')


if __name__ == '__main__':
    main()
