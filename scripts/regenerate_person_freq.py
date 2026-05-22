#!/usr/bin/env python3
"""
Regenerate `data/person_freq_df.csv` from the canonical parquet source.
Usage (from repo root):
    python3 scripts/regenerate_person_freq.py

Behavior:
- Reads `./data/relative_likelihoodd_delegates_persons.parquet` (expected to exist).
- Computes:
    person_freq = relative_likelihood_df.select_dtypes(include=np.number).sum(axis=1).drop_duplicates()
- If `./data/person_freq_df.csv` exists, checks whether it matches the computed series; if so, leaves it alone.
- Otherwise writes/overwrites `./data/person_freq_df.csv` with two columns: index and `mention_count`.
"""
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / 'data'
PARQUET_CANDIDATES = [
    DATA_DIR / 'relative_likelihood_delegates_persons.parquet',
    DATA_DIR / 'relative_likelihoodd_delegates_persons.parquet',
    DATA_DIR / 'relative_likelihood_diff_named.parquet',
]
OUT_CSV = DATA_DIR / 'person_freq_df.csv'
OUT_CSV_WITH_NAMES = DATA_DIR / 'person_freq_from_persons_per_date_with_names.csv'



def compute_person_freq_from_df(rl: pd.DataFrame) -> pd.Series:
    # sum numeric columns by row, then drop duplicates (as per canonical definition)
    numeric_sum = rl.select_dtypes(include=np.number).sum(axis=1)
    # drop_duplicates preserves the index values for the first occurrence
    person_freq = numeric_sum.drop_duplicates()
    person_freq.name = 'mention_count'
    return person_freq


def find_parquet_candidate(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def load_existing_csv(csv_path: Path) -> pd.Series | None:
    if not csv_path.exists():
        return None
    # Try reading with pandas and coerce to a single series of mention counts
    try:
        df = pd.read_csv(csv_path, index_col=0)
    except Exception:
        # fallback: try reading without index_col
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            return None
    # If the df has a column named mention_count, use it
    if 'mention_count' in df.columns:
        s = df['mention_count'].astype(float)
        s.index = s.index.astype(str)
        s.name = 'mention_count'
        return s
    # If df has single column, use that
    if df.shape[1] == 1:
        col = df.columns[0]
        s = df[col].astype(float)
        s.index = s.index.astype(str)
        s.name = 'mention_count'
        return s
    # Otherwise cannot interpret
    return None


def series_equal(a: pd.Series, b: pd.Series) -> bool:
    # Compare indices and values (allow numeric close)
    try:
        a2 = a.sort_index()
        b2 = b.sort_index()
    except Exception:
        return False
    if not a2.index.equals(b2.index):
        return False
    return np.allclose(a2.values.astype(float), b2.values.astype(float), atol=1e-8)


def main():
    parquet_path = find_parquet_candidate(PARQUET_CANDIDATES)
    if parquet_path is None:
        print('No parquet candidate found. Looked for:')
        for p in PARQUET_CANDIDATES:
            print('  -', p)
        sys.exit(2)
    rl = pd.read_parquet(parquet_path)
    computed = compute_person_freq_from_df(rl)

    existing = load_existing_csv(OUT_CSV)
    if existing is not None:
        # align indices as strings
        existing.index = existing.index.astype(str)
        computed.index = computed.index.astype(str)
        if series_equal(existing, computed):
            print(f"Existing CSV at {OUT_CSV} conforms to canonical computation — leaving unchanged.")
            return
        else:
            print(f"Existing CSV at {OUT_CSV} does NOT match computed person_freq; it will be replaced.")
    else:
        print(f"No usable existing CSV found at {OUT_CSV}; creating new one.")

    # Write computed to CSV (canonical)
    df_out = computed.to_frame()
    # Ensure index name
    if df_out.index.name is None:
        df_out.index.name = 'person'
    df_out.to_csv(OUT_CSV)
    print(f"Wrote computed person_freq to {OUT_CSV} (rows={len(df_out)}).")

    # If the original parquet contains a human-readable name column, also write a CSV with names
    name_cols = [c for c in ('person_name', 'name', 'deputy_name') if c in rl.columns]
    if name_cols:
        # prefer the first matching name column
        name_col = name_cols[0]
        names = rl[name_col].astype(str)
        # align to computed index and keep first occurrence for duplicated indices
        names = names.loc[computed.index.drop_duplicates(keep='first')]
        df_named = df_out.join(names.rename('person_name'), how='left')
        # write named CSV
        df_named.to_csv(OUT_CSV_WITH_NAMES)
        print(f"Wrote named person_freq to {OUT_CSV_WITH_NAMES} (rows={len(df_named)}).")


if __name__ == '__main__':
    main()
