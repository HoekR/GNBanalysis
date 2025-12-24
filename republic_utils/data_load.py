"""
Small data loading helpers that read `data/sources.json` and load canonical files with consistent dtypes.

Usage:
  from republic_utils.data_load import load_source, load_deputy_presence, map_resolutions_to_dates

This module assumes `data/sources.json` exists (created by the repo helper). It does not move files.
"""
import json
import os
from typing import Dict

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(__file__))
SOURCES_PATH = os.path.join(ROOT, 'data', 'sources.json')


def _read_manifest():
    if not os.path.exists(SOURCES_PATH):
        raise FileNotFoundError(f"Sources manifest not found: {SOURCES_PATH}")
    with open(SOURCES_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_source(key: str) -> Dict:
    m = _read_manifest()
    if key not in m:
        raise KeyError(f"Source key '{key}' not found in manifest")
    return m[key]


def load_deputy_presence(as_dataframe=True, prefer_parquet=True):
    """Load deputy presence using the manifest. Always casts deputy ids to string.

    Returns a DataFrame indexed by date (resolution_date) with columns deputy_id (strings).
    """
    m = load_source('deputy_presence')
    path = m['path']
    if not os.path.exists(path):
        raise FileNotFoundError(f"Deputy presence file not found at: {path}")
    if path.endswith('.parquet'):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, index_col=0)
    # ensure index is string dates and column ids are strings
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    return df


def load_resolutions_enriched():
    m = load_source('resolutions_enriched')
    path = m['path']
    if not os.path.exists(path):
        raise FileNotFoundError(f"Resolutions enriched file not found at: {path}")
    df = pd.read_parquet(path)
    return df


def map_resolutions_to_dates():
    """Return a Series mapping resolution_index -> resolution_date (strings).

    Notebooks can use this to aggregate resolution-level mentions to dates.
    """
    df = load_resolutions_enriched()
    idx = df.get('resolution_index') if 'resolution_index' in df.columns else df.index
    dates = df.get('resolution_date') if 'resolution_date' in df.columns else df.get('date')
    if dates is None:
        raise KeyError('No resolution_date or date column found in resolutions_enriched')
    s = pd.Series(dates.astype(str).values, index=idx.astype(str))
    return s


def load_delegate_names():
    """Load delegate/deputy metadata as a DataFrame with `deputy_id` as string.

    This prefers the manifest key `deputies_info` (JSON). If that key is missing
    or the file does not exist, it falls back to `data/delegate_names_df.csv`.
    The returned DataFrame will have `deputy_id` cast to string and empty strings
    filled for missing values.
    """
    # prefer manifest entry if present
    try:
        m = _read_manifest()
        if 'deputies_info' in m:
            path = m['deputies_info'].get('path')
            if path and os.path.exists(path):
                # attempt to read JSON (could be list of objects)
                df = pd.read_json(path)
                df = df.fillna('')
                if 'deputy_id' in df.columns:
                    df['deputy_id'] = df['deputy_id'].astype(str)
                    return df
    except Exception:
        # manifest missing or unreadable — fall through to CSV fallback
        pass

    # fallback: check the common locations for the legacy CSV used in notebooks
    root_dir = os.path.dirname(os.path.dirname(SOURCES_PATH))
    candidates = [
        os.path.join(root_dir, 'data', 'delegate_names_df.csv'),
        os.path.join(root_dir, 'delegate_names_df.csv'),
    ]
    for fallback in candidates:
        fallback = os.path.normpath(fallback)
        if os.path.exists(fallback):
            df = pd.read_csv(fallback, dtype=str).fillna('')
            if 'deputy_id' in df.columns:
                df['deputy_id'] = df['deputy_id'].astype(str)
            return df

    raise FileNotFoundError('Could not find deputy metadata: manifest entry not present and no fallback CSV found in expected locations')


def load_mention_counts():
    """Load a person-level mention-count Series (index: person id as str -> float).

    Manifest-aware: prefer a manifest entry `person_freq` (path to CSV), else
    fall back to common CSV `data/person_freq_from_persons_per_date_with_names.csv`.
    If no source is found, returns an empty Series.
    """
    try:
        m = _read_manifest()
    except Exception:
        m = {}

    # manifest-aware path first
    if isinstance(m, dict) and 'person_freq' in m:
        entry = m['person_freq']
        path = entry.get('path') if isinstance(entry, dict) else None
        if path and os.path.exists(path):
            df = pd.read_csv(path, index_col=0)
            if 'mention_count' in df.columns:
                s = df['mention_count'].astype(float)
                s.index = s.index.astype(str)
                return s

    # common fallback
    fallback = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'person_freq_from_persons_per_date_with_names.csv')
    if os.path.exists(fallback):
        df = pd.read_csv(fallback, index_col=0)
        if 'mention_count' in df.columns:
            s = df['mention_count'].astype(float)
            s.index = s.index.astype(str)
            return s

    # nothing found: return empty Series
    return pd.Series(dtype=float)

