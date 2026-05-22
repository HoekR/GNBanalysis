#!/usr/bin/env python3
"""Recompute clustering and t-SNE on composite RPP values.

Loads `results/individual/composite_rpp/composite_rpp.parquet`, runs PCA -> t-SNE,
clusters with KMeans, and saves coordinates, cluster labels, and plots.
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns


def load_composite(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df.index = df.index.map(lambda x: str(x))
    return df


def run_pipeline(df: pd.DataFrame, n_pca=50, tsne_perplexity=30, tsne_random=42, n_clusters=6):
    X = df.fillna(0).to_numpy(dtype=float)
    if X.shape[1] > n_pca:
        pca = PCA(n_components=n_pca, random_state=0)
        Xr = pca.fit_transform(X)
    else:
        Xr = X
    tsne = TSNE(n_components=2, perplexity=tsne_perplexity, random_state=tsne_random, init='pca')
    coords = tsne.fit_transform(Xr)
    km = KMeans(n_clusters=n_clusters, random_state=0)
    labels = km.fit_predict(Xr)
    return coords, labels


def plot_coords(coords, labels, out_png: Path, title='t-SNE of composite RPP'):
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8,6))
    palette = sns.color_palette('tab10', np.unique(labels).size)
    sns.scatterplot(x=coords[:,0], y=coords[:,1], hue=labels, palette=palette, legend='full', s=20)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--composite', default='results/individual/composite_rpp/composite_rpp.parquet')
    p.add_argument('--out-dir', default='results/analysis/composite_rpp')
    p.add_argument('--n-clusters', type=int, default=6)
    p.add_argument('--perplexity', type=float, default=30.0)
    args = p.parse_args(argv)

    comp = load_composite(Path(args.composite))
    coords, labels = run_pipeline(comp, n_pca=50, tsne_perplexity=args.perplexity, n_clusters=args.n_clusters)

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    coords_df = pd.DataFrame(coords, index=comp.index, columns=['tsne1','tsne2'])
    coords_df['cluster'] = labels
    coords_df.to_parquet(outdir / 'tsne_coords.parquet')
    coords_df.to_csv(outdir / 'tsne_coords.csv')

    # save clusters summary
    cluster_counts = coords_df['cluster'].value_counts().sort_index()
    cluster_counts.to_csv(outdir / 'composite_clusters_counts.tsv', sep='\t')
    coords_df[['cluster']].to_csv(outdir / 'composite_clusters.tsv', sep='\t')

    plot_coords(coords, labels, outdir / 'composite_tsne.png')
    print('Wrote tsne coords and clusters to', outdir)


if __name__ == '__main__':
    main()
