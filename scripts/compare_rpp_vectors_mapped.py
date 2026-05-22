#!/usr/bin/env python3
"""Filter non-person rows, map person IDs to short names, and regenerate compare report.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from scipy.stats import pearsonr


def safe_cosine(a, b):
    if np.all((a == 0)) and np.all((b == 0)):
        return np.nan
    # replace NaN with 0
    a = np.nan_to_num(a)
    b = np.nan_to_num(b)
    # if either vector is all zeros, cosine undefined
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
    root = Path('results/individual/passport_rpp_matrix')
    parquet_files = sorted(root.glob('*.parquet'))
    if not parquet_files:
        raise SystemExit('No passport_rpp_matrix parquet files found')
    src = parquet_files[-1]
    print('Using', src)

    rpp = pd.read_parquet(src)
    # ensure index are strings
    rpp.index = rpp.index.map(lambda x: str(x))

    # load and merge mapping files: persons_info.json, presidents_info.json, deputies_info.json
    def load_info(path: Path):
        if not path.exists():
            return {}
        with path.open('r', encoding='utf8') as f:
            raw = json.load(f)
        # Support two shapes: dict-of-columns (e.g., {'Id_persoon':{...}, 'short_name':{...}})
        # or list of rows [{...}, ...]
        mapping = {}
        if isinstance(raw, dict) and 'Id_persoon' in raw and 'short_name' in raw:
            id_map = raw['Id_persoon']
            name_map = raw['short_name']
            for k, pid in id_map.items():
                name = name_map.get(k) or raw.get('fullname', {}).get(k)
                if pid is None:
                    continue
                mapping[str(pid)] = str(name) if name is not None else str(pid)
        elif isinstance(raw, list):
            for row in raw:
                pid = row.get('Id_persoon') or row.get('id') or row.get('deputy_id')
                name = row.get('short_name') or row.get('shortname') or row.get('persoon') or row.get('name')
                if pid is None:
                    continue
                mapping[str(pid)] = str(name) if name is not None else str(pid)
        elif isinstance(raw, dict):
            # fallback: try keys are ids mapping to names
            # e.g., {"123": "Name", ...}
            for k, v in raw.items():
                try:
                    int(k)
                    mapping[str(k)] = str(v)
                except Exception:
                    continue
        return mapping

    # Load only `persons_info.json` as requested
    persons_map = load_info(Path('data/source/persons_info.json'))

    # Extra fallback: ensure we use `fullname` from persons_info.json when short_name missing
    ppath = Path('data/source/persons_info.json')
    if ppath.exists():
        try:
            raw = json.loads(ppath.read_text(encoding='utf8'))
            if isinstance(raw, dict) and 'Id_persoon' in raw:
                id_map = raw.get('Id_persoon', {})
                fullname_map = raw.get('fullname', {})
                short_map = raw.get('short_name', {})
                for k, pid in id_map.items():
                    if pid is None:
                        continue
                    sk = str(pid)
                    # prefer existing mapping (short_name), otherwise fullname
                    if sk not in persons_map or persons_map.get(sk) == sk:
                        name = short_map.get(k) or fullname_map.get(k)
                        if name:
                            persons_map[sk] = str(name)
        except Exception:
            pass

    # No processed-CSV fallback: mapping is sourced from `persons_info.json` only.

    # keep only numeric-index rows (person ids)
    is_person = rpp.index.to_series().str.match(r'^\d+$', na=False)
    filtered = rpp.loc[is_person]
    print(f'Filtered rows: {len(rpp)} -> {len(filtered)} (kept numeric IDs)')

    # map index to short names where available
    def map_name(idx):
        return persons_map.get(idx, idx)

    mapped_index = [map_name(i) for i in filtered.index.astype(str)]
    filtered = filtered.copy()
    filtered.index = mapped_index

    # detect role-prefixed columns
    cols = list(filtered.columns)
    roles = set([c.split('_', 1)[0] for c in cols if '_' in c])
    roles = sorted(roles)
    print('Detected roles:', roles)

    outdir = Path('results/analysis/compare_vectors_mapped')
    outdir.mkdir(parents=True, exist_ok=True)

    # within-person similarity between role vectors (for each person)
    # build per-role column lists
    role_cols = {r: [c for c in cols if c.startswith(r + '_')] for r in roles}

    rows = []
    for idx, row in filtered.iterrows():
        # For pairs, compute cosine and pearson between two role-specific vectors
        # We'll compute between first two roles if available
        if len(roles) < 2:
            break
        r0, r1 = roles[0], roles[1]
        # align both vectors to the same feature space (union of columns)
        cols_space = sorted(set(role_cols[r0]) | set(role_cols[r1]))
        v0 = row.reindex(cols_space).to_numpy(dtype=float)
        v1 = row.reindex(cols_space).to_numpy(dtype=float)
        cos = safe_cosine(v0, v1)
        pear = safe_pearson(v0, v1)
        # counts per role (non-NaN entries) using role-specific columns
        count0 = int(np.nansum(~np.isnan(row[role_cols[r0]].to_numpy(dtype=float))))
        count1 = int(np.nansum(~np.isnan(row[role_cols[r1]].to_numpy(dtype=float))))
        rows.append((idx, cos, pear, count0, count1))

    df_within = pd.DataFrame(rows, columns=['person', 'cosine', 'pearson', f'{roles[0]}_count', f'{roles[1]}_count'])
    df_within = df_within.sort_values('cosine').reset_index(drop=True)
    df_within.to_csv(outdir / 'within_person_similarity.tsv', sep='\t', index=False)
    print('Wrote', outdir / 'within_person_similarity.tsv')

    # build combined vectors for neighbor search (use all columns)
    combined = filtered.fillna(0).to_numpy(dtype=float)
    names = list(filtered.index)

    nn = NearestNeighbors(n_neighbors=6, metric='cosine')
    nn.fit(combined)
    dists, idxs = nn.kneighbors(combined)

    # sample first 20 persons for a human-readable neighbors file
    sample_n = min(20, len(names))
    rows = []
    for i in range(sample_n):
        src_name = names[i]
        neighbors = [(names[j], float(1 - d)) for j, d in zip(idxs[i][1:], dists[i][1:])]
        for rank, (nname, sim) in enumerate(neighbors, start=1):
            rows.append((src_name, rank, nname, sim))

    df_nei = pd.DataFrame(rows, columns=['person', 'rank', 'neighbor', 'similarity'])
    df_nei.to_csv(outdir / 'top_neighbors_sample.tsv', sep='\t', index=False)
    print('Wrote', outdir / 'top_neighbors_sample.tsv')

    # write a short markdown report
    report = outdir / 'report.mapped.md'
    with report.open('w', encoding='utf8') as fh:
        fh.write('# Compare RPP Vectors (mapped persons)\n\n')
        fh.write(f'Input: {src}\n\n')
        fh.write(f'Rows kept (persons): {len(filtered)}\n\n')
        fh.write('## Lowest within-person cosine (most different roles)\n\n')
        for _, r in df_within.sort_values('cosine').head(10).iterrows():
            fh.write(f"- {r['person']}: cosine={r['cosine']:.4f}, pearson={r['pearson']:.4f}, {roles[0]}_count={int(r[f'{roles[0]}_count'])}, {roles[1]}_count={int(r[f'{roles[1]}_count'])}\n")

        fh.write('\n## Sample neighbors\n\n')
        sample = df_nei.groupby('person').head(5)
        for person, grp in sample.groupby('person'):
            fh.write(f'### {person}\n')
            for _, g in grp.iterrows():
                fh.write(f"- {int(g['rank'])}. {g['neighbor']} (sim={g['similarity']:.4f})\n")
            fh.write('\n')

    print('Wrote', report)


if __name__ == '__main__':
    main()
