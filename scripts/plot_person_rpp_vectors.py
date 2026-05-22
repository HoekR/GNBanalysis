#!/usr/bin/env python3
"""Plot composite + role-specific RPP vectors for a person with aligned feature ordering.

Usage: run to generate a PNG for a given person id (default: first of top30)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    sns.set(style='whitegrid')
except Exception:
    sns = None


def plot_person(pid, top_k=50, outdir=Path('results/analysis/composite_rpp/plots')):
    outdir.mkdir(parents=True, exist_ok=True)
    passport = Path('results/individual/passport_rpp_matrix')
    pq_files = sorted(passport.glob('*.parquet'))
    if not pq_files:
        raise SystemExit('No passport_rpp_matrix file')
    rpp = pd.read_parquet(pq_files[-1])
    rpp.index = rpp.index.map(lambda x: str(x))

    composite_p = Path('results/individual/composite_rpp/composite_rpp.parquet')
    if not composite_p.exists():
        raise SystemExit('Missing composite run')
    composite = pd.read_parquet(composite_p)
    composite.index = composite.index.map(lambda x: str(x))

    # roles detection
    cols = list(rpp.columns)
    roles = sorted({c.split('_', 1)[0] for c in cols if '_' in c})
    role_cols = {r: [c for c in cols if c.startswith(r + '_')] for r in roles}

    pid_s = str(pid)
    if pid_s not in composite.index:
        raise SystemExit(f'Person {pid} not found in composite')

    # define global ordering: descending global column sum in composite (most important features first)
    col_sums = composite.sum(axis=0)
    ordered_cols = list(col_sums.sort_values(ascending=False).index)

    # choose top_k features to plot
    features = ordered_cols[:top_k]

    # extract vectors aligned to features
    comp_vec = composite.loc[pid_s].reindex(features).fillna(0).to_numpy(dtype=float)
    role_vecs = {}
    rpp_row = rpp.loc[pid_s] if pid_s in rpp.index else None
    for r, cols_r in role_cols.items():
        if rpp_row is None:
            role_vecs[r] = np.zeros(len(features), dtype=float)
            continue
        row_vals = rpp_row.reindex(features).fillna(0).to_numpy(dtype=float)
        # zero out features not belonging to this role
        mask = np.array([1.0 if f in cols_r else 0.0 for f in features], dtype=float)
        role_vecs[r] = row_vals * mask

    # plotting
    x = np.arange(len(features))
    width = 0.7 / (1 + len(role_vecs))

    plt.figure(figsize=(max(10, len(features)*0.15), 5))
    # composite in center
    offsets = []
    idx = -(len(role_vecs)//2)
    for r in sorted(role_vecs.keys()):
        offsets.append((r, idx))
        idx += 1
    # plot role bars
    colors = plt.cm.tab10.colors
    for i, (r, off) in enumerate(offsets):
        plt.bar(x + off*width, role_vecs[r], width=width, label=r, color=colors[i % len(colors)], alpha=0.8)
    # composite bar to the rightmost position
    plt.bar(x + (idx)*width, comp_vec, width=width, label='composite', color='k', alpha=0.9)

    plt.xticks(x, features, rotation=90, fontsize=8)
    plt.ylabel('RPP value')
    plt.title(f'RPP vectors for person {pid_s} (aligned top {top_k} features)')
    plt.legend()
    plt.tight_layout()
    outpng = outdir / f'person_{pid_s}_rpp_top{top_k}.png'
    plt.savefig(outpng)
    plt.close()
    print('Wrote', outpng)


if __name__ == '__main__':
    # default: plot first of top30 file
    top30 = Path('results/analysis/composite_rpp/top30_lowest_cosine.tsv')
    if top30.exists():
        df = pd.read_csv(top30, sep='\t')
        pid = df.loc[0, 'person']
    else:
        pid = input('Person id: ')
    plot_person(pid, top_k=50)
