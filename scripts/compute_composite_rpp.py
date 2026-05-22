#!/usr/bin/env python3
"""Compute composite RPP per person using log1p(count) weights and L2-normalize rows.

Saves results to `results/individual/composite_rpp/` and writes a small markdown summary.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors


def main():
    root = Path('results/individual/passport_rpp_matrix')
    parquet_files = sorted(root.glob('*.parquet'))
    if not parquet_files:
        raise SystemExit('No passport_rpp_matrix parquet files found')
    src = parquet_files[-1]
    print('Using', src)

    rpp = pd.read_parquet(src)
    rpp.index = rpp.index.map(lambda x: str(x))

    # detect role-prefixed columns
    cols = list(rpp.columns)
    roles = sorted({c.split('_', 1)[0] for c in cols if '_' in c})
    if not roles:
        raise SystemExit('No role-prefixed columns detected')
    print('Detected roles:', roles)

    role_cols = {r: [c for c in cols if c.startswith(r + '_')] for r in roles}

    # keep only numeric person rows (persons)
    is_person = rpp.index.to_series().str.match(r'^\d+$', na=False)
    persons = rpp.loc[is_person].copy()
    print(f'Persons kept: {len(persons)}')

    # union of all role columns will be the feature space for composites
    feature_cols = sorted(set().union(*role_cols.values()))

    # prepare output dataframe
    composite = pd.DataFrame(index=persons.index, columns=feature_cols, dtype=float)

    # compute per-person composite vector
    for pid, row in persons.iterrows():
        weighted = np.zeros(len(feature_cols), dtype=float)
        total_w = 0.0
        for r in roles:
            cols_r = role_cols[r]
            # count non-NaN entries for this role
            try:
                vec = row.reindex(cols_r).to_numpy(dtype=float)
            except Exception:
                vec = np.array([np.nan] * len(cols_r), dtype=float)
            count = float(np.nansum(~np.isnan(vec)))
            w = float(np.log1p(count))  # log1p weighting as requested
            if w <= 0:
                continue
            # reindex vec to full feature space
            aligned = pd.Series(row).reindex(feature_cols).fillna(0).to_numpy(dtype=float)
            # but ensure we only take values from role-specific columns for this role
            # build mask for cols_r
            mask = np.array([1.0 if c in cols_r else 0.0 for c in feature_cols], dtype=float)
            role_vec = aligned * mask
            weighted += w * role_vec
            total_w += w
        if total_w > 0:
            composite.loc[pid] = weighted / total_w
        else:
            composite.loc[pid] = 0.0

    # replace NaN with 0
    composite = composite.fillna(0.0)

    # L2-normalize rows
    arr = composite.to_numpy(dtype=float)
    arr_normed = normalize(arr, norm='l2', axis=1)
    composite.iloc[:, :] = arr_normed

    outdir = Path('results/individual/composite_rpp')
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / 'composite_rpp.parquet'
    composite.to_parquet(outfile)
    print('Wrote', outfile)

    # write small TSV with basic stats per person: total weight (sum log1p counts) and nonzero features
    stats_rows = []
    for pid, row in persons.iterrows():
        nonzero = int((composite.loc[pid].to_numpy(dtype=float) != 0).sum())
        stats_rows.append((pid, nonzero))
    df_stats = pd.DataFrame(stats_rows, columns=['person', 'nonzero_features'])
    df_stats.to_csv(outdir / 'composite_stats.tsv', sep='\t', index=False)
    print('Wrote', outdir / 'composite_stats.tsv')

    # quick neighbor sample using composite vectors
    names = list(composite.index)
    combined = composite.fillna(0).to_numpy(dtype=float)
    nn = NearestNeighbors(n_neighbors=6, metric='cosine')
    nn.fit(combined)
    dists, idxs = nn.kneighbors(combined)
    sample_n = min(20, len(names))
    rows = []
    for i in range(sample_n):
        src_name = names[i]
        neighbors = [(names[j], float(1 - d)) for j, d in zip(idxs[i][1:], dists[i][1:])]
        for rank, (nname, sim) in enumerate(neighbors, start=1):
            rows.append((src_name, rank, nname, sim))
    df_nei = pd.DataFrame(rows, columns=['person', 'rank', 'neighbor', 'similarity'])
    df_nei.to_csv(outdir / 'composite_top_neighbors_sample.tsv', sep='\t', index=False)
    print('Wrote', outdir / 'composite_top_neighbors_sample.tsv')

    # small markdown report
    report = Path('results/analysis/composite_rpp')
    report.mkdir(parents=True, exist_ok=True)
    rpt = report / 'report.composite.md'
    with rpt.open('w', encoding='utf8') as fh:
        fh.write('# Composite RPP (log1p counts, L2-normalized)\n\n')
        fh.write(f'Input: {src}\n\n')
        fh.write(f'Rows (persons): {len(composite)}\n\n')
        fh.write(f'Features (columns): {len(composite.columns)}\n\n')
        fh.write('Sample neighbors (first 10 persons)\n\n')
        sample = df_nei.groupby('person').head(5)
        for person, grp in sample.groupby('person'):
            fh.write(f'### {person}\n')
            for _, g in grp.iterrows():
                fh.write(f"- {int(g['rank'])}. {g['neighbor']} (sim={g['similarity']:.4f})\n")
            fh.write('\n')
    print('Wrote', rpt)


if __name__ == '__main__':
    main()
