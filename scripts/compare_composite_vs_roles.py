#!/usr/bin/env python3
"""Compare composite RPP vectors to role-specific RPP vectors (cosine + Pearson).

Outputs per-person similarities and a short markdown summary.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    sns.set(style='whitegrid')
except Exception:
    sns = None


def safe_cosine(a, b):
    a = np.nan_to_num(a)
    b = np.nan_to_num(b)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return np.nan
    return float(cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0])


def safe_pearson(a, b):
    a = np.nan_to_num(a)
    b = np.nan_to_num(b)
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    try:
        return float(pearsonr(a, b)[0])
    except Exception:
        return np.nan


def main():
    passport_dir = Path('results/individual/passport_rpp_matrix')
    composite_path = Path('results/individual/composite_rpp/composite_rpp.parquet')

    pq_files = sorted(passport_dir.glob('*.parquet'))
    if not pq_files or not composite_path.exists():
        raise SystemExit('Missing passport matrix or composite run')
    src = pq_files[-1]
    print('Using', src)

    rpp = pd.read_parquet(src)
    rpp.index = rpp.index.map(lambda x: str(x))
    composite = pd.read_parquet(composite_path)
    composite.index = composite.index.map(lambda x: str(x))

    # detect role columns
    cols = list(rpp.columns)
    roles = sorted({c.split('_', 1)[0] for c in cols if '_' in c})
    if not roles:
        raise SystemExit('No role-prefixed columns')
    role_cols = {r: [c for c in cols if c.startswith(r + '_')] for r in roles}

    # persons intersection
    is_person = rpp.index.to_series().str.match(r'^\d+$', na=False)
    persons = rpp.loc[is_person]
    persons_idx = [i for i in persons.index if i in composite.index]
    print(f'Persons to compare: {len(persons_idx)}')

    rows = []
    for pid in persons_idx:
        row = persons.loc[pid]
        comp = composite.loc[pid].reindex(composite.columns).to_numpy(dtype=float)
        for r in roles:
            cols_r = role_cols[r]
            role_vec = row.reindex(composite.columns).fillna(0).to_numpy(dtype=float)
            # zero out columns not in this role
            mask = np.array([1.0 if c in cols_r else 0.0 for c in composite.columns], dtype=float)
            role_vec = role_vec * mask
            cos = safe_cosine(comp, role_vec)
            pear = safe_pearson(comp, role_vec)
            count = int(np.nansum(~np.isnan(row[cols_r].to_numpy(dtype=float))))
            rows.append((pid, r, cos, pear, count))

    df = pd.DataFrame(rows, columns=['person', 'role', 'cosine', 'pearson', 'role_count'])
    outdir = Path('results/analysis/composite_rpp')
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / 'composite_vs_roles.tsv', sep='\t', index=False)
    print('Wrote', outdir / 'composite_vs_roles.tsv')

    # write small summary: average cosine per role
    summary = df.groupby('role').agg({'cosine': 'mean', 'pearson': 'mean', 'role_count': 'mean'}).reset_index()
    summary.to_csv(outdir / 'composite_vs_roles_summary.tsv', sep='\t', index=False)
    print('Wrote', outdir / 'composite_vs_roles_summary.tsv')

    rpt = outdir / 'report.composite.compare.md'
    with rpt.open('w', encoding='utf8') as fh:
        fh.write('# Composite vs Role-specific RPP comparison\n\n')
        fh.write(f'Input passport: {src}\n')
        fh.write(f'Composite: {composite_path}\n\n')
        fh.write('## Role summary (mean similarities)\n\n')
        for _, s in summary.iterrows():
            fh.write(f"- {s['role']}: mean_cosine={s['cosine']:.4f}, mean_pearson={s['pearson']:.4f}, mean_role_count={s['role_count']:.1f}\n")
    print('Wrote', rpt)

    # Additional analysis & plots
    # 1) lowest per-person cosine (across roles)
    min_cos = df.groupby('person').agg({'cosine': 'min'}).reset_index()
    min_cos = min_cos.sort_values('cosine').reset_index(drop=True)
    min_cos.to_csv(outdir / 'lowest_per_person_cosine.tsv', sep='\t', index=False)
    print('Wrote', outdir / 'lowest_per_person_cosine.tsv')

    # 2) distributions per role (hist + KDE)
    plt.figure(figsize=(8, 5))
    for r in df['role'].unique():
        vals = df.loc[df['role'] == r, 'cosine'].dropna()
        if len(vals) == 0:
            continue
        if sns is not None:
            sns.kdeplot(vals, label=r, fill=False)
        else:
            plt.hist(vals, bins=50, alpha=0.4, label=r, density=True)
    plt.xlabel('Cosine similarity (composite vs role)')
    plt.legend()
    plt.title('Cosine distribution per role')
    plt.tight_layout()
    plt.savefig(outdir / 'cosine_distribution_per_role.png')
    plt.close()
    print('Wrote', outdir / 'cosine_distribution_per_role.png')

    # 3) boxplot per role
    plt.figure(figsize=(8, 5))
    try:
        if sns is not None:
            sns.boxplot(x='role', y='cosine', data=df)
        else:
            df.boxplot(column='cosine', by='role', grid=False)
    except Exception:
        pass
    plt.xlabel('Role')
    plt.ylabel('Cosine')
    plt.title('Cosine (composite vs role) by role')
    plt.tight_layout()
    plt.savefig(outdir / 'cosine_boxplot_by_role.png')
    plt.close()
    print('Wrote', outdir / 'cosine_boxplot_by_role.png')

    # 4) scatter: min cosine vs role_count (per person)
    merged = df.merge(min_cos, on='person', suffixes=('', '_min'))
    # for plot, collapse to one point per person using min cosine and max role_count
    per_person = merged.groupby('person').agg({'cosine_min': 'first', 'role_count': 'max'}).reset_index()
    plt.figure(figsize=(7, 5))
    plt.scatter(per_person['role_count'], per_person['cosine_min'], alpha=0.4, s=8)
    plt.xscale('symlog')
    plt.xlabel('Role count (per-person)')
    plt.ylabel('Min cosine across roles (composite vs role)')
    plt.title('Min cosine vs role count')
    plt.tight_layout()
    plt.savefig(outdir / 'min_cosine_vs_role_count.png')
    plt.close()
    print('Wrote', outdir / 'min_cosine_vs_role_count.png')


if __name__ == '__main__':
    main()
