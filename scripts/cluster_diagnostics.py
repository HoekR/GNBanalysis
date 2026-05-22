#!/usr/bin/env python3
"""Compute clustering diagnostics: silhouette score, intra-cluster cosine coherence,
and top features per cluster. Writes CSVs to results/analysis/composite_rpp/cluster_diagnostics.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import argparse
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize


def load_composite(path):
    comp = pd.read_parquet(path)
    comp.index = comp.index.map(lambda x: str(x))
    return comp


def load_persons_labels(tsne_persons_csv):
    df = pd.read_csv(tsne_persons_csv)
    # detect person id column: prefer explicit 'person' or 'index', else the first unnamed/leftmost column
    if 'person' in df.columns:
        df['person'] = df['person'].astype(str)
    elif 'index' in df.columns:
        df['person'] = df['index'].astype(str)
    else:
        # pick first column that is not tsne_1/tsne_2/cluster/name
        excluded = {'tsne_1', 'tsne_2', 'cluster', 'name'}
        for c in df.columns:
            if c not in excluded:
                df['person'] = df[c].astype(str)
                break
    if 'cluster' not in df.columns:
        # try alternatives
        for c in df.columns:
            if 'cluster' in c.lower():
                df['cluster'] = df[c]
                break
    return df[['person','cluster']]


def avg_pairwise_cosine(X):
    # X rows = samples; compute mean pairwise cosine similarity (excluding self)
    if len(X) < 2:
        return 1.0
    Xn = normalize(X, axis=1)
    M = np.dot(Xn, Xn.T)
    n = M.shape[0]
    # exclude diagonal
    s = (M.sum() - n) / (n*(n-1))
    return float(s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--composite', default='results/individual/composite_rpp/composite_rpp.parquet')
    p.add_argument('--persons-csv', default='results/analysis/composite_rpp/tsne_runA/tsne/persons_tsne.csv')
    p.add_argument('--out-root', default='results/analysis/composite_rpp/cluster_diagnostics')
    p.add_argument('--top-features', type=int, default=20)
    args = p.parse_args()

    out = Path(args.out_root)
    out.mkdir(parents=True, exist_ok=True)

    comp = load_composite(args.composite)
    persons = load_persons_labels(args.persons_csv)

    # align persons present in both
    inter = set(comp.index).intersection(set(persons['person'].astype(str)))
    if not inter:
        raise SystemExit('No overlapping person IDs between composite and persons CSV')

    persons = persons[persons['person'].isin(inter)].set_index('person')
    comp_sub = comp.loc[sorted(inter)].fillna(0)

    labels = persons.loc[comp_sub.index, 'cluster'].astype(int).values
    X = comp_sub.values.astype(float)

    # silhouette (use cosine metric if available)
    try:
        sil = silhouette_score(X, labels, metric='cosine')
    except Exception:
        sil = silhouette_score(X, labels, metric='euclidean')

    overall = pd.DataFrame([{'silhouette': float(sil), 'n_samples': X.shape[0], 'n_features': X.shape[1]}])
    overall.to_csv(out / 'overall_metrics.csv', index=False)

    # per-cluster coherence (avg pairwise cosine) and sizes
    clusters = []
    for cl in sorted(np.unique(labels)):
        idx = np.where(labels == cl)[0]
        rows = X[idx, :]
        size = rows.shape[0]
        coherence = avg_pairwise_cosine(rows) if size > 0 else np.nan
        clusters.append({'cluster': int(cl), 'size': int(size), 'coherence_cosine': float(coherence)})
    pd.DataFrame(clusters).to_csv(out / 'cluster_coherence.csv', index=False)

    # top features per cluster (by summed composite weight)
    feat_list = []
    features = list(comp_sub.columns)
    for cl in sorted(np.unique(labels)):
        members = comp_sub.iloc[np.where(labels == cl)[0]]
        if members.shape[0] == 0:
            continue
        sums = members.sum(axis=0).sort_values(ascending=False).head(args.top_features)
        for rank, (feat, val) in enumerate(sums.items(), start=1):
            feat_list.append({'cluster': int(cl), 'rank': int(rank), 'feature': feat, 'value': float(val)})
    pd.DataFrame(feat_list).to_csv(out / 'cluster_top_features.csv', index=False)

    # write a short TXT summary
    with open(out / 'summary.txt', 'w', encoding='utf8') as fh:
        fh.write(f'Silhouette (cosine/euclidean fallback): {sil:.4f}\n')
        fh.write(f'Clusters: {len(clusters)}\n')
        for c in clusters:
            fh.write(f"cluster {c['cluster']}: size={c['size']}, coherence_cosine={c['coherence_cosine']:.4f}\n")

    print('Wrote diagnostics to', out)


if __name__ == '__main__':
    main()
