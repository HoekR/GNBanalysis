"""
Sanitize and derive canonical source files.

Run this script locally (it may be large):
  python -m republic_utils.sanitize_sources

What it does:
 - Creates `data/source/` and `data/processed/` if not present.
 - Copies canonical raw files into `data/source/` if they exist in `data/` (safe, no overwrite by default).
 - Sanitizes `persoon_functie.json` into `data/processed/persoon_functie_sanitized.csv`:
     * picks an id field (try 'person_id', 'deputy_id', 'id'), casts to string
     * picks a name field (try 'deputy_name','name','persoon'), truncates long names to 80 chars
     * deduplicates by id (first occurrence kept)
 - Deduplicates presence matrices (e.g., `deputy_presence.csv` / parquet) into
   `data/processed/deputy_presence_dedup.parquet` by collapsing duplicate column ids via `max`.

Note: this script does not alter your original `data/` files; it writes derived files into `data/source/` and `data/processed/`.
"""
import os
import shutil
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SRC_DIR = DATA / 'source'
PROC_DIR = DATA / 'processed'


def ensure_dirs():
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)


def copy_if_exists(src: Path, dest: Path, overwrite=False):
    if not src.exists():
        return False
    if dest.exists() and not overwrite:
        return False
    shutil.copy2(src, dest)
    return True


def sanitize_persoon_functie():
    # prefer data/persoon_functie.json then others
    candidates = [DATA / 'persoon_functie.json', DATA / 'persoon_functie.pkl']
    src = next((c for c in candidates if c.exists()), None)
    if src is None:
        print('No persoon_functie source found to sanitize')
        return
    print('Sanitizing', src)
    try:
        if src.suffix == '.pkl':
            df = pd.read_pickle(src)
        else:
            df = pd.read_json(src)
    except Exception:
        # attempt lines-orientated read
        df = pd.read_json(src, lines=True)
    # find id column
    id_cols = [c for c in df.columns if c.lower() in ('person_id','persoon_id','deputy_id','id','personid')]
    name_cols = [c for c in df.columns if c.lower() in ('deputy_name','name','persoon','persoon_naam','volledige_naam')]
    id_col = id_cols[0] if id_cols else df.columns[0]
    name_col = name_cols[0] if name_cols else (df.columns[1] if len(df.columns)>1 else df.columns[0])
    print('Using id col:', id_col, 'name col:', name_col)
    df[id_col] = df[id_col].astype(str)
    # create cleaned name and short_name
    # remove leading '-,' or repeated leading hyphens/commas/whitespace that appear in some full names
    cleaned = df[name_col].astype(str).fillna('').str.replace(r'^[\-,\s]+', '', regex=True).str.strip()
    df['cleaned_name'] = cleaned
    df['short_name'] = cleaned.str[:80]
    # deduplicate by id (keep first)
    out = df.drop_duplicates(subset=[id_col]).copy()
    out = out[[id_col, name_col, 'short_name'] + [c for c in out.columns if c not in (id_col, name_col, 'short_name')]]
    out_path = PROC_DIR / 'persoon_functie_sanitized.csv'
    out.to_csv(out_path, index=False)
    print('Wrote sanitized persoon_functie to', out_path)
    # Also write an editable persons_info.json to data/source (deduplicated by first occurrence)
    persons_info_rows = []
    for _, r in out.iterrows():
        row = {
            'person_id': str(r[id_col]),
            'name': str(r.get('cleaned_name', r.get(name_col, r.get('short_name','')))),
            'short_name': r['short_name']
        }
        # include other fields if present (but avoid non-serializable types)
        persons_info_rows.append(row)
    persons_info_path = SRC_DIR / 'persons_info.json'
    with open(persons_info_path, 'w', encoding='utf-8') as f:
        json.dump(persons_info_rows, f, ensure_ascii=False, indent=2)
    print('Wrote editable persons_info.json to', persons_info_path)


def dedupe_presence_matrix(name='deputy_presence'):
    # identify file (parquet preferred)
    pq = DATA / f'{name}.parquet'
    csv = DATA / f'{name}.csv'
    src = pq if pq.exists() else (csv if csv.exists() else None)
    if src is None:
        print('No presence file found for', name)
        return
    print('Loading presence from', src)
    if src.suffix == '.parquet':
        df = pd.read_parquet(src)
    else:
        df = pd.read_csv(src, index_col=0)
    # cast ids to str
    df.columns = df.columns.astype(str)
    # detect duplicates
    cols = list(df.columns)
    dup_counts = {}
    for c in cols:
        dup_counts[c] = dup_counts.get(c, 0) + 1
    duplicates = {k: v for k, v in dup_counts.items() if v > 1}
    if duplicates:
        print('Found duplicate column ids:', duplicates)
        # collapse duplicates by taking max across columns with same name
        unique_cols = []
        assembled = {}
        for col in cols:
            if col not in assembled:
                assembled[col] = df[[c for c in cols if c == col]].max(axis=1)
            # else already handled
        df2 = pd.DataFrame(assembled)
    else:
        print('No duplicate columns found')
        df2 = df
    out_parquet = PROC_DIR / f'{name}_dedup.parquet'
    out_csv = PROC_DIR / f'{name}_dedup.csv'
    df2.to_parquet(out_parquet)
    df2.to_csv(out_csv)
    print('Wrote deduplicated presence to', out_parquet, 'and', out_csv)


def main():
    ensure_dirs()
    # Copy canonical inputs that already exist in data/ into data/source (no overwrite)
    to_copy = [
        DATA / 'deputy_presence.parquet',
        DATA / 'deputy_presence.csv',
        DATA / 'president_presence.parquet',
        DATA / 'president_presence.csv',
        DATA / 'deputies_info.json',
        DATA / 'presidents_info.json',
        DATA / 'df_enriched_updated_20251117_162252.parquet',
        DATA / 'persoon_functie.json'
    ]
    for s in to_copy:
        if s.exists():
            dest = SRC_DIR / s.name
            copied = copy_if_exists(s, dest, overwrite=False)
            if copied:
                print('Copied', s.name, '->', dest)

    # sanitize persoon_functie
    sanitize_persoon_functie()
    # dedupe deputy presence and president presence
    dedupe_presence_matrix('deputy_presence')
    dedupe_presence_matrix('president_presence')


if __name__ == '__main__':
    main()
