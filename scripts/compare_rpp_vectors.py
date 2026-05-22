#!/usr/bin/env python3
"""Compare RPP vectors (delegate vs president) using cosine and Pearson similarity.

Saves per-person within-role similarities and top-N neighbor tables for combined vectors.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--parquet', default='results/individual/passport_rpp_matrix/4f2ee179e3.parquet')
    p.add_argument('--outdir', default='results/analysis/compare_vectors')
    p.add_argument('--min-nonzero', type=int, default=1, help='Minimum non-zero entries per role to compute similarity')
    p.add_argument('--top-n', type=int, default=5, help='Top-N neighbors to compute for selected persons')
    return p.parse_args()


def split_role_columns(df):
    # columns like 'president_12345', 'delegate_6789'
    role_map = {}
    for col in df.columns:
        if '_' in col:
            role, sid = col.split('_', 1)
        else:
            role, sid = col, col
        role_map.setdefault(role, []).append((sid, col))
    return role_map


def build_role_matrix(df, role_map, role):
    items = role_map.get(role, [])
    ids = [sid for sid, col in items]
    cols = [col for sid, col in items]
    if not cols:
        # return empty dataframe with same index
        return pd.DataFrame(index=df.index)
    mat = df[cols].copy()
    # rename columns to plain ids for alignment
    mat.columns = ids
    # fill missing with 0 (interpreted as no deviation)
    mat = mat.fillna(0.0)
    return mat


def cosine_sim(a, b):
    # handle zero vectors
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


def pearson_sim(a, b):
    # return Pearson correlation
    if a.size == 0 or b.size == 0:
        return np.nan
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def top_neighbors_cosine(matrix, persons, top_n=5):
    # matrix: rows persons x features
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=top_n+1, metric='cosine').fit(matrix.values)
    distances, indices = nbrs.kneighbors(matrix.loc[persons].values)
    # convert distances (cosine distance) to similarity
    sims = 1 - distances
    out = {}
    idx_map = list(matrix.index)
    for i, pid in enumerate(persons):
        neighs = [(idx_map[idx], float(s)) for idx, s in zip(indices[i,1:], sims[i,1:])]
        out[pid] = neighs
    return out


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.parquet)
    role_map = split_role_columns(df)
    # detect role names
    roles = list(role_map.keys())
    print('Detected roles:', roles)
    # build matrices
    pres = build_role_matrix(df, role_map, 'president')
    depl = build_role_matrix(df, role_map, 'delegate')
    # within-person similarities
    rows = []
    all_ids = sorted(set(depl.columns.tolist()) | set(pres.columns.tolist()))
    for pid in df.index:
        a_full = pd.Series(0.0, index=all_ids)
        b_full = pd.Series(0.0, index=all_ids)
        if pid in depl.index:
            a_full.loc[depl.columns] = depl.loc[pid].values
        if pid in pres.index:
            b_full.loc[pres.columns] = pres.loc[pid].values
        # apply min-nonzero filter
        if (a_full != 0).sum() < args.min_nonzero and (b_full != 0).sum() < args.min_nonzero:
            cos = np.nan
            pear = np.nan
        else:
            cos = cosine_sim(a_full.values, b_full.values)
            pear = pearson_sim(a_full.values, b_full.values)
        rows.append((pid, int((a_full!=0).sum()), int((b_full!=0).sum()), cos, pear))
    res_df = pd.DataFrame(rows, columns=['person','delegate_nonzero','president_nonzero','cosine','pearson']).set_index('person')
    res_df.to_csv(outdir/'within_person_similarity.tsv', sep='\t')
    print('Wrote', outdir/'within_person_similarity.tsv')

    # histogram plots (save) - try with matplotlib if available
    try:
        import matplotlib.pyplot as plt
        plt.figure()
        res_df['cosine'].dropna().hist(bins=50)
        plt.title('Within-person cosine similarity (delegate vs president)')
        plt.xlabel('cosine')
        plt.savefig(outdir/'within_cosine_hist.png')
        plt.close()
        plt.figure()
        res_df['pearson'].dropna().hist(bins=50)
        plt.title('Within-person Pearson similarity (delegate vs president)')
        plt.xlabel('pearson')
        plt.savefig(outdir/'within_pearson_hist.png')
        plt.close()
        print('Saved histograms')
    except Exception:
        print('matplotlib not available; skipped plots')

    # between-person: build combined matrix (delegate cols then president cols)
    combined = pd.concat([depl.reindex(columns=sorted(depl.columns)).fillna(0.0), pres.reindex(columns=sorted(pres.columns)).fillna(0.0)], axis=1)
    # select sample of persons to compute neighbors for: top by abs mean
    try:
        abs_mean = df.abs().mean(axis=1).sort_values(ascending=False)
        sample_persons = list(abs_mean.head(100).index)
    except Exception:
        sample_persons = list(df.index[:100])
    neighs = top_neighbors_cosine(combined, sample_persons, top_n=args.top_n)
    # flatten neighbors to dataframe
    rows = []
    for pid, lst in neighs.items():
        for rank,(nid, sim) in enumerate(lst, start=1):
            rows.append((pid, rank, nid, sim))
    neigh_df = pd.DataFrame(rows, columns=['person','rank','neighbor','cosine_sim'])
    neigh_df.to_csv(outdir/'top_neighbors_sample.tsv', sep='\t', index=False)
    print('Wrote', outdir/'top_neighbors_sample.tsv')


if __name__ == '__main__':
    main()
