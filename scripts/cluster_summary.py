#!/usr/bin/env python3
"""
Summarize clusters for person embeddings/projections.

Produces the following outputs in `data/` (new files; does not overwrite source files):
- `data/cluster_summary.csv` : one row per cluster with size, mean_mention_count, centroid (as JSON string), and representative medoid id
- `data/cluster_top_profile_features.csv` : cluster × top-N profile features (feature, mean_value, delta_vs_overall)
- `data/cluster_representatives.csv` : cluster × representative members (top by mention_count and medoid)
- `data/person_info_trunc.json` : mapping of person id -> truncated display name (does NOT replace existing `person_info.json`)

Usage: run from repo root:
    python3 scripts/cluster_summary.py

The script is conservative: it searches for likely input files and exits with a helpful message
if none are found. It will not overwrite existing source files; outputs are written with
`cluster_summary`/`_trunc` suffixes.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from typing import Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / 'data'


EMB_CANDIDATES = [
    DATA_DIR / 'person_autoencoder_embeddings_with_clusters.parquet',
    DATA_DIR / 'person_mds_coords_profiles_z_with_ae_and_clusters.csv',
    DATA_DIR / 'person_mds_coords_profiles_z_with_ae.csv',
    DATA_DIR / 'person_autoencoder_embeddings.parquet',
]

PROFILES_CANDIDATES = [
    DATA_DIR / 'person_profiles_z.csv',
    DATA_DIR / 'relative_likelihood_diff_named.csv',
]

FREQ_WITH_NAMES = DATA_DIR / 'person_freq_from_persons_per_date_with_names.csv'
FREQ_CANONICAL = DATA_DIR / 'person_freq_df.csv'

OUT_CLUSTER_SUMMARY = DATA_DIR / 'cluster_summary.csv'
OUT_CLUSTER_TOP = DATA_DIR / 'cluster_top_profile_features.csv'
OUT_CLUSTER_REPS = DATA_DIR / 'cluster_representatives.csv'
OUT_PERSON_TRUNC = DATA_DIR / 'person_info_trunc.json'


def find_first(cands: list[Path]) -> Optional[Path]:
    for p in cands:
        if p.exists():
            return p
    return None


def pick_cluster_col(df: pd.DataFrame) -> Optional[str]:
    candidates = ['cluster', 'dbscan_label', 'ae_cluster', 'ae_dbscan_label', 'ae_label']
    for c in candidates:
        if c in df.columns:
            return c
    # fallback heuristics
    for c in df.columns:
        if 'cluster' in str(c).lower() or 'label' in str(c).lower():
            return c
    return None


def abbrev_name(full: str) -> str:
    """Return a truncated/abbreviated display name for plotting.

    Examples:
    - "Smith, John" -> "Smith, J."
    - "John Smith" -> "Smith, J."
    - "Smith, J." -> "Smith, J." (unchanged)
    """
    if not isinstance(full, str) or full.strip() == '':
        return ''
    s = full.strip()
    # If already abbreviated
    if ',' in s and len(s.split(',')) >= 2:
        last, rest = [x.strip() for x in s.split(',', 1)]
        first = rest.split()[0] if rest else ''
        initial = (first[0] + '.') if first else ''
        return f"{last}, {initial}" if initial else last
    parts = s.split()
    if len(parts) == 1:
        return parts[0]
    last = parts[-1]
    first = parts[0]
    initial = (first[0] + '.') if first else ''
    return f"{last}, {initial}"


def load_embeddings() -> pd.DataFrame:
    p = find_first(EMB_CANDIDATES)
    if p is None:
        print('No embeddings/projection file found. Looked for:')
        for c in EMB_CANDIDATES:
            print(' -', c)
        sys.exit(2)
    if p.suffix == '.parquet':
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p, index_col=0)
    # ensure index strings
    df.index = df.index.astype(str)
    return df


def load_profiles() -> Optional[pd.DataFrame]:
    p = find_first(PROFILES_CANDIDATES)
    if p is None:
        return None
    if p.suffix == '.parquet':
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p, index_col=0)
    df.index = df.index.astype(str)
    return df


def load_freq_with_names() -> Optional[pd.DataFrame]:
    if FREQ_WITH_NAMES.exists():
        try:
            df = pd.read_csv(FREQ_WITH_NAMES, index_col=0)
            df.index = df.index.astype(str)
            return df
        except Exception:
            return None
    if FREQ_CANONICAL.exists():
        try:
            df = pd.read_csv(FREQ_CANONICAL, index_col=0)
            df.index = df.index.astype(str)
            return df
        except Exception:
            return None
    return None


def cluster_summary():
    emb = load_embeddings()
    profiles = load_profiles()
    freq = load_freq_with_names()

    cluster_col = pick_cluster_col(emb)
    if cluster_col is None:
        print('No cluster column found in embeddings. Add cluster labels first.')
        sys.exit(2)

    # columns that are numerical embedding dims
    emb_cols = [c for c in emb.columns if np.issubdtype(emb[c].dtype, np.number) and c != cluster_col]
    if not emb_cols:
        # if all columns are numeric and clustering columns appended, try using all numeric columns
        emb_cols = [c for c in emb.columns if np.issubdtype(emb[c].dtype, np.number)]

    # Prepare mention_count mapping if available
    mention_ser = None
    if freq is not None:
        if 'mention_count' in freq.columns:
            mention_ser = freq['mention_count'].astype(float)
        elif freq.shape[1] >= 1:
            mention_ser = freq.iloc[:, 0].astype(float)
        if mention_ser is not None:
            mention_ser.index = mention_ser.index.astype(str)

    # Prepare person_name mapping
    name_ser = None
    if freq is not None and 'person_name' in freq.columns:
        name_ser = freq['person_name'].astype(str)
        name_ser.index = name_ser.index.astype(str)
    else:
        # try embeddings df for name-like columns
        for c in ('person_name', 'person', 'name'):
            if c in emb.columns:
                name_ser = emb[c].astype(str)
                name_ser.index = name_ser.index.astype(str)
                break

    # Build summary containers
    rows = []
    top_features_rows = []
    rep_rows = []
    trunc_map = {}

    clusters = sorted(emb[cluster_col].dropna().unique(), key=lambda x: (x == -1, x))
    overall_profile_mean = None
    if profiles is not None:
        overall_profile_mean = profiles.select_dtypes(include=[np.number]).mean(axis=0)

    for cl in clusters:
        sub = emb.loc[emb[cluster_col] == cl]
        size = len(sub)
        mean_mention = float(sub.index.map(mention_ser).dropna().astype(float).mean()) if mention_ser is not None else float(np.nan)
        centroid = sub[emb_cols].mean(axis=0).to_numpy().tolist() if emb_cols else []

        # medoid: member closest to centroid (in embedding space)
        medoid_id = ''
        if emb_cols and size > 0:
            X = sub[emb_cols].values
            c = np.array(centroid)
            dists = np.linalg.norm(X - c.reshape(1, -1), axis=1)
            medoid_idx = np.argmin(dists)
            medoid_id = sub.index[medoid_idx]

        rows.append({'cluster': str(cl), 'size': int(size), 'mean_mention_count': mean_mention, 'medoid': medoid_id, 'centroid': json.dumps(centroid)})

        # top profile features: mean per feature within cluster vs overall mean
        if profiles is not None and overall_profile_mean is not None:
            # align profiles to cluster members
            p_sub = profiles.reindex(sub.index).select_dtypes(include=[np.number])
            mean_profile = p_sub.mean(axis=0)
            delta = (mean_profile - overall_profile_mean).fillna(0)
            # pick top positive features
            topn = 12
            top_features = delta.sort_values(ascending=False).head(topn)
            for feat, val in top_features.items():
                top_features_rows.append({'cluster': str(cl), 'feature': feat, 'mean_value': float(mean_profile.get(feat, np.nan)), 'delta_vs_overall': float(val)})

        # representatives: top-K by mention_count and medoid
        rep_list = []
        if mention_ser is not None:
            mention_sub = mention_ser.reindex(sub.index).fillna(0).astype(float)
            topk = mention_sub.sort_values(ascending=False).head(10)
            rep_list = topk.index.tolist()
        else:
            rep_list = sub.index[:10].tolist()

        # record reps with mention_count and truncated name
        for rank, pid in enumerate(rep_list, start=1):
            m = float(mention_ser.get(pid, np.nan)) if mention_ser is not None else float(np.nan)
            name = (name_ser.get(pid) if name_ser is not None else None) or ''
            trunc = abbrev_name(name) if name else abbrev_name(pid)
            trunc_map[str(pid)] = trunc
            rep_rows.append({'cluster': str(cl), 'rank': rank, 'person_id': str(pid), 'person_name': name, 'truncated_name': trunc, 'mention_count': m})

        # also include medoid as a representative if not already
        if medoid_id and medoid_id not in rep_list:
            name = (name_ser.get(medoid_id) if name_ser is not None else None) or ''
            trunc = abbrev_name(name) if name else abbrev_name(medoid_id)
            trunc_map[str(medoid_id)] = trunc
            rep_rows.append({'cluster': str(cl), 'rank': 0, 'person_id': str(medoid_id), 'person_name': name, 'truncated_name': trunc, 'mention_count': float(mention_ser.get(medoid_id, np.nan)) if mention_ser is not None else float(np.nan)})

    # Write outputs (do not overwrite existing source files)
    pd.DataFrame(rows).to_csv(OUT_CLUSTER_SUMMARY, index=False)
    print('Wrote cluster summary to', OUT_CLUSTER_SUMMARY)
    if top_features_rows:
        pd.DataFrame(top_features_rows).to_csv(OUT_CLUSTER_TOP, index=False)
        print('Wrote cluster top profile features to', OUT_CLUSTER_TOP)
    pd.DataFrame(rep_rows).to_csv(OUT_CLUSTER_REPS, index=False)
    print('Wrote cluster representatives to', OUT_CLUSTER_REPS)

    # write truncated name mapping; do NOT overwrite an existing person_info.json
    with open(OUT_PERSON_TRUNC, 'w', encoding='utf-8') as fh:
        json.dump(trunc_map, fh, ensure_ascii=False, indent=2)
    print('Wrote truncated person info to', OUT_PERSON_TRUNC)


if __name__ == '__main__':
    cluster_summary()