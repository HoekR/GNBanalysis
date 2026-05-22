#!/usr/bin/env python3
"""Compute t-SNE on composite RPP, cluster persons, cluster delegate features,
and save plots and CSVs with name mappings.

Outputs:
- results/analysis/composite_rpp/tsne/persons_tsne.csv
- results/analysis/composite_rpp/tsne/persons_tsne.html (interactive plot)
- results/analysis/composite_rpp/tsne/persons_tsne.png (static)
- results/analysis/composite_rpp/delegate_clusters/delegate_clusters.csv
- results/analysis/composite_rpp/delegate_clusters/cluster_{i}_top_persons.csv
"""
from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import matplotlib.pyplot as plt


def load_persons_map():
    base = Path('data/source')
    mapping = {}
    p = base / 'persons_info.json'
    if not p.exists():
        return mapping
    raw = json.loads(p.read_text(encoding='utf8'))
    if isinstance(raw, dict) and 'Id_persoon' in raw:
        id_map = raw.get('Id_persoon', {})
        short_map = raw.get('short_name', {})
        fullname_map = raw.get('fullname', {})
        for k, pid in id_map.items():
            if pid is None:
                continue
            pid_s = str(pid)
            name = short_map.get(k) or fullname_map.get(k)
            mapping[pid_s] = name or pid_s
    elif isinstance(raw, list):
        for row in raw:
            pid = row.get('Id_persoon') or row.get('id')
            name = row.get('short_name') or row.get('fullname') or row.get('persoon') or row.get('name')
            if pid is not None:
                mapping[str(pid)] = name or str(pid)
    return mapping


def load_delegate_map():
    base = Path('data/source')
    mapping = {}
    p = base / 'deputies_info.json'
    if not p.exists():
        return mapping
    raw = json.loads(p.read_text(encoding='utf8'))
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                int(k)
                mapping[str(k)] = str(v)
            except Exception:
                continue
    elif isinstance(raw, list):
        for row in raw:
            pid = row.get('Id_persoon') or row.get('id')
            name = row.get('short_name') or row.get('fullname') or row.get('persoon') or row.get('name')
            if pid is not None:
                mapping[str(pid)] = name or str(pid)
    return mapping


def map_feature_to_name(col, delegate_map, president_map):
    # col like 'delegate_12345' or 'president_54321'
    if col.startswith('delegate_'):
        key = col.split('_', 1)[1]
        return delegate_map.get(key, key)
    if col.startswith('president_'):
        key = col.split('_', 1)[1]
        return president_map.get(key, key)
    return col


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--composite', default='results/individual/composite_rpp/composite_rpp.parquet')
    p.add_argument('--out-root', default='results/analysis/composite_rpp')
    p.add_argument('--persons-clusters', type=int, default=8)
    p.add_argument('--delegate-clusters', type=int, default=12)
    p.add_argument('--perplexity', type=float, default=30.0)
    args = p.parse_args()

    comp_path = Path(args.composite)
    if not comp_path.exists():
        raise FileNotFoundError('Composite RPP parquet not found')
    comp = pd.read_parquet(comp_path)
    comp.index = comp.index.map(lambda x: str(x))

    persons_map = load_persons_map()
    delegate_map = load_delegate_map()
    # presidents mapping also via deputies file if present
    president_map = delegate_map

    out_root = Path(args.out_root)
    tsne_dir = out_root / 'tsne'
    tsne_dir.mkdir(parents=True, exist_ok=True)

    # standardize rows before PCA/TSNE
    X = comp.fillna(0).values
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)

    # optional PCA to speed up TSNE; ensure n_components > 0
    max_pc = min(50, Xs.shape[1]-1, Xs.shape[0]-1)
    if max_pc > 0:
        pca = PCA(n_components=max_pc)
        Xp = pca.fit_transform(Xs)
    else:
        Xp = Xs

    # Defensive checks: ensure Xp is finite and non-degenerate before TSNE
    if not np.isfinite(Xp).all():
        print('Warning: non-finite values detected in PCA output; replacing with 0')
        Xp = np.nan_to_num(Xp, nan=0.0, posinf=0.0, neginf=0.0)

    # If any PCA dimension has zero variance (constant), add tiny jitter to avoid numerical issues in TSNE
    col_std = np.std(Xp, axis=0)
    if np.any(col_std == 0):
        print('Warning: zero-variance PCA components detected; adding tiny jitter to avoid division by zero')
        rng = np.random.RandomState(0)
        jitter = rng.normal(scale=1e-8, size=Xp.shape)
        Xp = Xp + jitter

    # TSNE parameters vary across sklearn versions (n_iter vs max_iter)
    try:
        tsne = TSNE(n_components=2, perplexity=args.perplexity, n_iter=1000, random_state=0, init='pca')
        X_tsne = tsne.fit_transform(Xp)
    except TypeError:
        tsne = TSNE(n_components=2, perplexity=args.perplexity, max_iter=1000, random_state=0, init='pca')
        X_tsne = tsne.fit_transform(Xp)

    # cluster persons
    km = KMeans(n_clusters=args.persons_clusters, random_state=0)
    labels = km.fit_predict(Xp)

    persons_df = pd.DataFrame(X_tsne, index=comp.index, columns=['tsne_1','tsne_2'])
    persons_df['cluster'] = labels
    persons_df['name'] = persons_df.index.map(lambda pid: persons_map.get(pid, pid))
    persons_df.to_csv(tsne_dir / 'persons_tsne.csv')

    # interactive plot with plotly
    fig = px.scatter(persons_df.reset_index(), x='tsne_1', y='tsne_2', color=persons_df['cluster'].astype(str), hover_data=['index','name'])
    html_out = tsne_dir / 'persons_tsne.html'
    fig.write_html(str(html_out), include_plotlyjs='cdn')

    # static png
    png_out = tsne_dir / 'persons_tsne.png'
    try:
        fig.write_image(str(png_out), width=1000, height=800)
    except Exception:
        # write_image may not work if orca / kaleido missing; fall back to matplotlib scatter
        plt.figure(figsize=(10,8))
        scatter = plt.scatter(persons_df['tsne_1'], persons_df['tsne_2'], c=persons_df['cluster'], cmap='tab10', s=8)
        plt.title('t-SNE persons')
        plt.xlabel('tsne_1')
        plt.ylabel('tsne_2')
        plt.savefig(png_out)
        plt.close()

    print('Wrote t-SNE outputs to', tsne_dir)

    # cluster delegate features (columns)
    cols = [c for c in comp.columns if c.startswith('delegate_')]
    if cols:
        C = comp[cols].fillna(0).values.T  # rows = delegate features
        # normalize each delegate vector
        Cn = StandardScaler(with_mean=False, with_std=True).fit_transform(C)
        # KMeans
        dc = KMeans(n_clusters=args.delegate_clusters, random_state=0)
        dlabels = dc.fit_predict(Cn)
        del_df = pd.DataFrame({'feature': cols, 'cluster': dlabels})
        # map feature to deputy name by stripping prefix
        del_df['delegate_id'] = del_df['feature'].map(lambda x: x.split('_',1)[1])
        del_df['delegate_name'] = del_df['delegate_id'].map(lambda k: delegate_map.get(k, k))
        out_dir = out_root / 'delegate_clusters'
        out_dir.mkdir(parents=True, exist_ok=True)
        del_df.to_csv(out_dir / 'delegate_clusters.csv', index=False)

        # for each delegate cluster, compute top persons by summed composite over delegates in cluster
        for cl in sorted(del_df['cluster'].unique()):
            members = del_df.loc[del_df['cluster'] == cl, 'feature'].tolist()
            if not members:
                continue
            person_scores = comp[members].sum(axis=1).sort_values(ascending=False)
            top_persons = person_scores.head(200).reset_index()
            top_persons.columns = ['person', 'score']
            top_persons['name'] = top_persons['person'].map(lambda pid: persons_map.get(str(pid), str(pid)))
            top_persons.to_csv(out_dir / f'cluster_{cl}_top_persons.csv', index=False)

        print('Wrote delegate clusters to', out_dir)
    else:
        print('No delegate features found; skipping delegate clustering')


if __name__ == '__main__':
    main()
